from typing import Self

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer

from tiny_serve.kv_cache import SeatKVCache
from tiny_serve.qwen3.rope import Qwen3RotaryEmbedding, apply_rotary_pos_emb
from tiny_serve.sampling import sample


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
        self,
        input_ids: torch.Tensor,
        kv_cache: SeatKVCache,
        seats: list[int],
    ) -> tuple[torch.Tensor, SeatKVCache]:
        """Return the logits for each token in the input_ids, and the updated kv_cache."""
        hidden_states = self.embed_tokens(input_ids)

        seq_len = input_ids.shape[1]
        position_ids = kv_cache.lengths[seats].unsqueeze(1) + torch.arange(seq_len)

        total_len = int(kv_cache.lengths[seats].max()) + seq_len
        slots = torch.arange(total_len)
        attention_mask = slots > position_ids.unsqueeze(2)  # rows, seq_len, total_len
        attention_mask = attention_mask.unsqueeze(1)  # rows, 1, seq_len, total_len (1 = all heads)

        position_ids = position_ids.to(input_ids.device)
        attention_mask = attention_mask.to(input_ids.device)

        position_embeddings = self.rotary_embedding(hidden_states, position_ids)

        for layer_idx, layer in enumerate(self.layers):
            hidden_states, _ = layer(
                hidden_states,
                position_embeddings=position_embeddings,
                kv_cache=kv_cache,
                layer_idx=layer_idx,
                attention_mask=attention_mask,
                seats=seats,
            )

        kv_cache.advance(seats, num_tokens=seq_len)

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
        batch_size, prompt_len = input_ids.shape
        seats = list(range(batch_size))
        kv_cache = SeatKVCache(
            num_layers=len(self.layers),
            num_seats=batch_size,
            max_len=prompt_len + max_new_tokens,
            num_heads=8,
            head_dim=128,
            device=input_ids.device,
        )
        finished = torch.zeros(batch_size, 1, dtype=torch.bool, device=input_ids.device)

        # Read the prompts
        if attention_mask is None:
            logits, _ = self(input_ids, kv_cache, seats)
            last_logits = logits[:, -1, :]
        else:
            # The lengths differ, so each prompt goes to its seat alone and without its pads
            rows = []
            for seat in seats:
                prompt = input_ids[seat][attention_mask[seat] == 1].unsqueeze(0)
                logits, _ = self(prompt, kv_cache, [seat])
                rows.append(logits[:, -1, :])
            last_logits = torch.cat(rows)

        for step in range(max_new_tokens):
            next_token = sample(last_logits, temperature=temperature, top_k=top_k, top_p=top_p)

            if end_token_id is not None:
                finished = finished | (next_token == end_token_id)
                next_token = next_token.masked_fill(finished, end_token_id)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            if end_token_id is not None and finished.all():
                break
            if step == max_new_tokens - 1:
                break
            logits, _ = self(next_token, kv_cache, seats)
            last_logits = logits[:, -1, :]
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
        kv_cache: SeatKVCache,
        layer_idx: int,
        seats: list[int],
        attention_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, SeatKVCache]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)

        # Self-attention
        hidden_states, kv_cache = self.self_attn(
            hidden_states,
            attn_mask=attention_mask,
            position_embeddings=position_embeddings,
            kv_cache=kv_cache,
            layer_idx=layer_idx,
            seats=seats,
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
        kv_cache: SeatKVCache,
        layer_idx: int,
        seats: list[int],
        attn_mask: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
    ) -> tuple[torch.Tensor, SeatKVCache]:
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

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        total_len = attn_mask.shape[-1]
        kv_cache.write(layer=layer_idx, seats=seats, new_k=k, new_v=v)
        k = kv_cache.k[layer_idx, seats, :, :total_len]  # bz, 8, total_len, 128
        v = kv_cache.v[layer_idx, seats, :, :total_len]

        k = k.repeat_interleave(2, dim=1)  # bz, 16, total_len, 128
        v = v.repeat_interleave(2, dim=1)  # bz, 16, total_len, 128

        qk_attn_scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim**0.5)

        # True = hide. The model builds this mask from the length of each seat.
        qk_attn_scores = qk_attn_scores.masked_fill(attn_mask, float("-inf"))

        attn_probs = torch.nn.functional.softmax(qk_attn_scores, dim=-1)
        # attn_probs = bz, 16, seq_len, total_len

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
