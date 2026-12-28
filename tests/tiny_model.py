import torch

from tiny_serve.kv_cache import StaticKVCache
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.rope import Qwen3RotaryEmbedding


def tiny_random_model() -> Qwen3ForCausalLM_own:
    """A 2-layer model with random weights, small enough to run on the CPU."""
    with torch.device("meta"):
        model = Qwen3ForCausalLM_own()
    model.layers = model.layers[:2]
    # A vocabulary of 1000 instead of 151936, so there are far fewer weights to fill
    model.embed_tokens = torch.nn.Embedding(1000, 1024, device="meta")
    model.lm_head.weight = model.embed_tokens.weight
    model.to_empty(device="cpu")
    # to_empty leaves junk in the weights. Norm weights start at 1, the rest random.
    for param in model.parameters():
        if param.dim() == 1:
            torch.nn.init.ones_(param)
        else:
            torch.nn.init.normal_(param, std=0.02)
    model.rotary_embedding = Qwen3RotaryEmbedding()
    return model


def tiny_cache(
    num_slots: int = 1, max_len: int = 8, device: torch.device | str = "cpu"
) -> StaticKVCache:
    """An empty cache that fits tiny_random_model."""
    return StaticKVCache(
        num_layers=2,
        num_slots=num_slots,
        max_len=max_len,
        num_heads=8,
        head_dim=128,
        device=device,
    )
