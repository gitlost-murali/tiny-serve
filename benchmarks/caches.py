"""Build a cache that fits Qwen3-0.6B."""

from tiny_serve.kv_cache import StaticKVCache
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own


def static_cache(model: Qwen3ForCausalLM_own, num_slots: int, max_len: int) -> StaticKVCache:
    return StaticKVCache(
        num_layers=len(model.layers),
        num_slots=num_slots,
        max_len=max_len,
        num_heads=8,
        head_dim=128,
        device=model.device,
    )
