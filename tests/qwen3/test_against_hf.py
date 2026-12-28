import pytest
import torch
from transformers import AutoModelForCausalLM, Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3Attention as HFQwen3Attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer as HFQwen3DecoderLayer
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP as HFQwen3MLP
from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm as HFQwen3RMSNorm
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding as HFQwen3RotaryEmbedding

from tiny_serve.kv_cache import StaticKVCache
from tiny_serve.qwen3.model import (
    Qwen3Attention,
    Qwen3DecoderLayer,
    Qwen3ForCausalLM_own,
    Qwen3MLP,
    Qwen3RMSNorm,
)
from tiny_serve.qwen3.rope import Qwen3RotaryEmbedding
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer


@pytest.mark.integration
def test_matches_hf():
    model_id = "Qwen/Qwen3-0.6B"
    input_ids = Qwen3Tokenizer(model_id).tokenize("Hello, how are you?")["input_ids"]

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, use_kernels=False
    )
    model = Qwen3ForCausalLM_own.from_hf(model_id)

    with torch.no_grad():
        hf_outputs = hf_model(input_ids, output_hidden_states=True)
        embeddings = model.embed_tokens(input_ids)
        cache = StaticKVCache(
            num_layers=28, num_slots=1, max_len=input_ids.shape[1], num_heads=8, head_dim=128
        )
        logits, _ = model(input_ids, kv_cache=cache, slots=[0])

    # hidden_states[0] is what goes into the first decoder layer
    torch.testing.assert_close(embeddings, hf_outputs.hidden_states[0])
    # Fails until the real decoder layers are in place
    torch.testing.assert_close(logits, hf_outputs.logits, rtol=0, atol=1e-3)


def test_mlp_matches_hf():
    # Same random weights and dummy input for both, so nothing is downloaded
    hf_mlp = HFQwen3MLP(Qwen3Config(hidden_size=1024, intermediate_size=3072))
    mlp = Qwen3MLP(input_dim=1024, up_proj=3072, output_dim=1024)
    mlp.load_state_dict(hf_mlp.state_dict())
    hidden_states = torch.randn(2, 5, 1024)

    with torch.no_grad():
        torch.testing.assert_close(mlp(hidden_states), hf_mlp(hidden_states))


def test_rmsnorm_matches_hf():
    hf_norm = HFQwen3RMSNorm(1024, eps=1e-6)
    torch.nn.init.normal_(hf_norm.weight)  # starts as all ones, which would hide a missing weight
    norm = Qwen3RMSNorm(dim=1024, eps=1e-6)
    norm.load_state_dict(hf_norm.state_dict())
    hidden_states = torch.randn(2, 5, 1024)
    hidden_states[0] *= 1e-3  # eps only matters for tiny values

    with torch.no_grad():
        torch.testing.assert_close(norm(hidden_states), hf_norm(hidden_states))


def test_attention_matches_hf():
    config = Qwen3Config(
        hidden_size=1024,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        attn_implementation="sdpa",  # with no mask given, HF's sdpa applies a causal one
    )
    hf_attention = HFQwen3Attention(config, layer_idx=0)
    attention = Qwen3Attention(
        input_dim=config.hidden_size,
        q_dim=config.num_attention_heads * config.head_dim,
        k_dim=config.num_key_value_heads * config.head_dim,
        v_dim=config.num_key_value_heads * config.head_dim,
        head_dim=config.head_dim,
    )
    attention.load_state_dict(hf_attention.state_dict())
    hidden_states = torch.randn(2, 5, 1024)
    position_ids = torch.arange(5)[None]
    hf_position_embeddings = HFQwen3RotaryEmbedding(config)(hidden_states, position_ids)
    position_embeddings = Qwen3RotaryEmbedding()(hidden_states, position_ids)
    cache = StaticKVCache(num_layers=1, num_slots=2, max_len=5, num_heads=8, head_dim=128)
    mask = torch.ones(1, 1, 5, 5, dtype=torch.bool).triu(diagonal=1)  # True = hide

    with torch.no_grad():
        hf_output, _ = hf_attention(hidden_states, hf_position_embeddings, attention_mask=None)
        output, _ = attention(hidden_states, cache, 0, [0, 1], mask, position_embeddings)

    torch.testing.assert_close(output, hf_output, rtol=0, atol=1e-5)


def test_decoder_layer_matches_hf():
    config = Qwen3Config(
        hidden_size=1024,
        intermediate_size=3072,
        num_attention_heads=16,
        num_key_value_heads=8,
        head_dim=128,
        rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        attn_implementation="sdpa",  # with no mask given, HF's sdpa applies a causal one
    )
    hf_layer = HFQwen3DecoderLayer(config, layer_idx=0)
    # Norm weights start as all ones, which would hide the two norms being swapped
    torch.nn.init.normal_(hf_layer.input_layernorm.weight)
    torch.nn.init.normal_(hf_layer.post_attention_layernorm.weight)
    layer = Qwen3DecoderLayer()
    layer.load_state_dict(hf_layer.state_dict())
    hidden_states = torch.randn(2, 5, 1024)
    position_ids = torch.arange(5)[None]
    hf_position_embeddings = HFQwen3RotaryEmbedding(config)(hidden_states, position_ids)
    position_embeddings = Qwen3RotaryEmbedding()(hidden_states, position_ids)
    cache = StaticKVCache(num_layers=1, num_slots=2, max_len=5, num_heads=8, head_dim=128)
    mask = torch.ones(1, 1, 5, 5, dtype=torch.bool).triu(diagonal=1)  # True = hide

    with torch.no_grad():
        hf_output = hf_layer(hidden_states, position_embeddings=hf_position_embeddings)
        output, _ = layer(hidden_states, cache, 0, [0, 1], mask, position_embeddings)

    torch.testing.assert_close(output, hf_output, rtol=0, atol=1e-5)
