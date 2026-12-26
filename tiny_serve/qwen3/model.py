from dataclasses import dataclass
from typing import Self

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from tiny_serve.qwen3.rope import Qwen3RotaryEmbedding, apply_rotary_pos_emb
from tiny_serve.sampling import sample


@dataclass
class KVCache:
    """A cache for the key and value tensors of the attention layers."""

    k: torch.Tensor
    v: torch.Tensor

    def update(self, new_k: torch.Tensor, new_v: torch.Tensor) -> None:
        """Append new key and value tensors to the cache."""
        self.k = torch.cat([self.k, new_k], dim=2)  # along token dim
        self.v = torch.cat([self.v, new_v], dim=2)


class Qwen3ForCausalLM_own(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(151936, 1024)
        self.lm_head = torch.nn.Linear(1024, 151936, bias=False)
        # tie_word_embeddings=true in the config
        self.lm_head.weight = self.embed_tokens.weight

        self.layers = torch.nn.ModuleList([Qwen3DecoderLayer() for _ in range(28)])
        self.norm = Qwen3RMSNorm(dim=1024, eps=1e-6)
        self.rotary_embedding = Qwen3RotaryEmbedding()

    def forward(
        self, input_ids: torch.Tensor, kv_cache: list[KVCache | None], attention_mask=None
    ) -> tuple[torch.Tensor, list[KVCache]]:
        hidden_states = self.embed_tokens(input_ids)

        # position embeddings
        seq_len = input_ids.shape[1]

        kv_cache_len = 0 if kv_cache == [None] * len(self.layers) else kv_cache[0].k.shape[2]

        position_ids = torch.arange(
            start=kv_cache_len, end=kv_cache_len + seq_len, device=input_ids.device
        ).unsqueeze(0)  # gives shape (1, seq_len)
        position_embeddings = self.rotary_embedding(hidden_states, position_ids)

        for layer_idx, layer in enumerate(self.layers):
            kv_layer_cache = kv_cache[layer_idx] if kv_cache[layer_idx] is not None else None
            hidden_states, kv_layer_cache = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                kv_cache=kv_layer_cache,
                attention_mask=attention_mask,
            )
            kv_cache[layer_idx] = kv_layer_cache

        hidden_states = self.norm(hidden_states)

        logits = self.lm_head(hidden_states)
        return logits, kv_cache  # bz, seq_len, vocab_size

    @classmethod
    def from_hf(cls, repo_id: str = "Qwen/Qwen3-0.6B") -> Self:
        """Build the model with the weights from Hugging Face, in float32."""
        with torch.device("meta"):
            model = cls()

        checkpoint = load_file(hf_hub_download(repo_id, "model.safetensors"))
        state_dict = {
            name.removeprefix("model."): tensor.to(torch.float32)
            for name, tensor in checkpoint.items()
        }
        # assign=True puts the loaded tensors in the model. Meta tensors can't be copied into.
        model.load_state_dict(state_dict, strict=True, assign=True)

        # assign gave lm_head its own tensor, so tie it to the embedding again
        model.lm_head.weight = model.embed_tokens.weight
        # inv_freq is not in the checkpoint, so it is still on meta. Build it again for real.
        model.rotary_embedding = Qwen3RotaryEmbedding()
        return model

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 20,
        end_token_id: int | None = None,
        temperature: float = 0,
        top_k: int | None = None,
        top_p: float | None = None,
    ) -> torch.Tensor:
        """Generate tokens autoregressively."""
        kv_cache: list[KVCache | None] = [None] * len(self.layers)
        finished = torch.zeros(input_ids.shape[0], 1, dtype=torch.bool, device=input_ids.device)

        next_input = input_ids

        for _ in range(max_new_tokens):
            logits, kv_cache = self(
                next_input, kv_cache=kv_cache, attention_mask=attention_mask
            )  # bz, seq_len, vocab_size

            next_token = sample(logits[:, -1, :], temperature=temperature, top_k=top_k, top_p=top_p)

            if end_token_id is not None:
                finished = finished | (next_token == end_token_id)
                next_token = next_token.masked_fill(finished, end_token_id)

            input_ids = torch.cat([input_ids, next_token], dim=1)
            next_input = next_token
            attention_mask = (
                torch.cat([attention_mask, torch.ones_like(next_token)], dim=1)
                if attention_mask is not None
                else None
            )

            if end_token_id is not None and finished.all():
                break
        return input_ids


class Qwen3DecoderLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = Qwen3Attention(
            input_dim=1024, q_dim=2048, k_dim=1024, v_dim=1024, head_dim=128
        )
        self.mlp = Qwen3MLP(input_dim=1024, up_proj=3072, output_dim=1024)
        self.input_layernorm = Qwen3RMSNorm(dim=1024, eps=1e-6)
        self.post_attention_layernorm = Qwen3RMSNorm(dim=1024, eps=1e-6)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_embeddings=None,
        kv_cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, KVCache]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self-attention
        hidden_states, kv_cache = self.self_attn(
            hidden_states,
            attn_mask=attention_mask,
            position_embeddings=position_embeddings,
            kv_cache=kv_cache,
        )

        hidden_states = residual + hidden_states

        # fully connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, kv_cache


class Qwen3Attention(torch.nn.Module):
    def __init__(self, input_dim: int, q_dim: int, k_dim: int, v_dim: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.q_proj = torch.nn.Linear(input_dim, q_dim, bias=False)
        self.k_proj = torch.nn.Linear(input_dim, k_dim, bias=False)
        self.v_proj = torch.nn.Linear(input_dim, v_dim, bias=False)
        self.o_proj = torch.nn.Linear(q_dim, input_dim, bias=False)
        self.q_norm = Qwen3RMSNorm(dim=self.head_dim, eps=1e-6)
        self.k_norm = Qwen3RMSNorm(dim=self.head_dim, eps=1e-6)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attn_mask=None,
        position_embeddings=None,
        kv_cache: KVCache | None = None,
    ) -> tuple[torch.Tensor, KVCache | None]:
        batch_size, seq_len, hidden_dim = hidden_states.size()
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(batch_size, seq_len, -1, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, -1, self.head_dim).transpose(
            1, 2
        )  # bz, num_heads, seq_len, 128
        v = v.view(batch_size, seq_len, -1, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        # None until the full model passes cos and sin down to every layer
        if position_embeddings is not None:
            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if kv_cache is None:
            kv_cache = KVCache(k=k, v=v)
        else:
            kv_cache.update(new_k=k, new_v=v)
            k = kv_cache.k
            v = kv_cache.v

        k = k.repeat_interleave(2, dim=1)  # bz, 16, seq-len, 128
        v = v.repeat_interleave(2, dim=1)  # bz, 16, seq-len, 128

        qk_attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)

        # mask future values
        mask = torch.ones(seq_len, seq_len, dtype=torch.bool, device=hidden_states.device)

        mask = torch.triu(mask, diagonal=1)

        if attn_mask is not None:
            # mask = seq_len, seq_len -> bz, 1, seq_len, seq_len
            # attn_mask = bz, seq_len -> bz, 1, 1, seq_len
            mask = mask.repeat(batch_size, 1, 1, 1) | (attn_mask.unsqueeze(1).unsqueeze(2) == 0)
            # A pad must see itself. If its whole row is -inf, softmax gives nan.
            total_len = k.shape[2]  # cached + new
            itself = torch.eye(total_len, dtype=torch.bool, device=hidden_states.device)[-seq_len:]
            mask = mask & ~itself

        # now, mask only the future tokens - the upper diagonal
        qk_attn_scores = qk_attn_scores.masked_fill(mask, float("-inf"))

        attn_probs = torch.nn.functional.softmax(qk_attn_scores, dim=-1)
        # attn_probs = bz, 16, seq_len, seq_len

        attn_output = torch.matmul(attn_probs, v)
        # attn_output = bz, 16, seq_len, 128

        hidden_states = self.o_proj(attn_output.transpose(1, 2).reshape(batch_size, seq_len, -1))

        return hidden_states, kv_cache


class Qwen3MLP(torch.nn.Module):
    def __init__(self, input_dim: int, up_proj: int, output_dim: int):
        super().__init__()
        self.gate_proj = torch.nn.Linear(input_dim, up_proj, bias=False)
        self.up_proj = torch.nn.Linear(input_dim, up_proj, bias=False)
        self.down_proj = torch.nn.Linear(up_proj, output_dim, bias=False)
        self.act_fn = torch.nn.SiLU()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        up_proj = self.up_proj(hidden_states)
        gate_proj = self.act_fn(self.gate_proj(hidden_states))
        hidden_states = gate_proj * up_proj
        hidden_states = self.down_proj(hidden_states)
        return hidden_states


class Qwen3RMSNorm(torch.nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)
        hidden_states = hidden_states * variance
        return (self.weight * hidden_states).to(hidden_states_dtype)


class Qwen3Tokenizer:
    def __init__(self, model_name_or_path: str = "Qwen/Qwen3-0.6B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    def tokenize(self, prompt: str):
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        return self.tokenizer([text], return_tensors="pt")

    def decode(self, output_ids, skip_special_tokens=True):
        return self.tokenizer.decode(output_ids, skip_special_tokens=skip_special_tokens)


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Qwen3ForCausalLM_own.from_hf().to(device)
    print(f"running on {next(model.parameters()).device}")
    with torch.no_grad():
        qwen3_tokenizer = Qwen3Tokenizer()
        input_ids = qwen3_tokenizer.tokenize("Hello, I am an NPC")
        outputs = model.generate(input_ids["input_ids"].to(device), max_new_tokens=20)
        text_output = qwen3_tokenizer.decode(outputs, skip_special_tokens=False)
        print(text_output)
