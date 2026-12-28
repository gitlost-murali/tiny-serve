import pytest
import torch

from tests.tiny_model import tiny_cache, tiny_random_model
from tiny_serve.kv_cache import StaticKVCache
from tiny_serve.qwen3.model import Qwen3Attention, Qwen3ForCausalLM_own
from tiny_serve.qwen3.rope import Qwen3RotaryEmbedding

VOCAB_SIZE = 151936


@pytest.fixture
def model():
    # The meta device tracks shapes without allocating the ~1.2 GB of weights.
    with torch.device("meta"):
        return Qwen3ForCausalLM_own()


def test_forward_returns_logits_for_every_token(model):
    input_ids = torch.zeros((2, 5), dtype=torch.long, device="meta")

    cache = StaticKVCache(
        num_layers=28, num_slots=2, max_len=5, num_heads=8, head_dim=128, device="meta"
    )

    logits, _ = model(input_ids, kv_cache=cache, slots=[0, 1])

    assert logits.shape == (2, 5, VOCAB_SIZE)


def test_lm_head_is_tied_to_embeddings(model):
    assert model.lm_head.weight is model.embed_tokens.weight


def test_attention_with_cache_matches_without():
    attention = Qwen3Attention(input_dim=1024, q_dim=2048, k_dim=1024, v_dim=1024, head_dim=128)
    hidden_states = torch.randn(1, 5, 1024)
    cos, sin = Qwen3RotaryEmbedding()(hidden_states, torch.arange(5).unsqueeze(0))
    mask = torch.ones(1, 1, 5, 5, dtype=torch.bool).triu(diagonal=1)  # True = hide
    # Slot 0 gets all 5 tokens at once, slot 1 gets 4 and then 1
    cache = StaticKVCache(num_layers=1, num_slots=2, max_len=5, num_heads=8, head_dim=128)

    with torch.no_grad():
        expected, _ = attention(hidden_states, cache, 0, [0], mask, (cos, sin))

        attention(hidden_states[:, :4], cache, 0, [1], mask[:, :, :4, :4], (cos[:, :4], sin[:, :4]))
        cache.advance(slots=[1], num_tokens=4)
        last, _ = attention(
            hidden_states[:, 4:], cache, 0, [1], mask[:, :, 4:], (cos[:, 4:], sin[:, 4:])
        )

    torch.testing.assert_close(last, expected[:, 4:], rtol=0, atol=1e-5)


def test_model_with_cache_matches_without():
    torch.manual_seed(0)
    model = tiny_random_model()
    input_ids = torch.randint(0, 1000, (1, 5))

    with torch.no_grad():
        expected, _ = model(input_ids, kv_cache=tiny_cache(), slots=[0])

        # First 4 tokens, then the 5th alone with the cache
        cache = tiny_cache()
        model(input_ids[:, :4], kv_cache=cache, slots=[0])
        last, _ = model(input_ids[:, 4:], kv_cache=cache, slots=[0])

    torch.testing.assert_close(last, expected[:, 4:], rtol=0, atol=1e-5)


def test_prompt_joins_in_a_used_slot():
    model = tiny_random_model()
    a, b, c = (torch.randint(0, 1000, (1, num_tokens)) for num_tokens in (4, 6, 3))
    cache = tiny_cache(num_slots=2)

    with torch.no_grad():
        b_alone, _ = model(b, kv_cache=tiny_cache(), slots=[0])
        c_alone, _ = model(c, kv_cache=tiny_cache(), slots=[0])

        # A sits in slot 0 and B in slot 1
        model(a, kv_cache=cache, slots=[0])
        model(b[:, :5], kv_cache=cache, slots=[1])

        # A leaves and C takes its slot. A's old tokens are still in there.
        cache.lengths[0] = 0
        c_prompt, _ = model(c[:, :2], kv_cache=cache, slots=[0])

        # C and B get their next token in the same step
        both, _ = model(torch.cat([c[:, 2:], b[:, 5:]]), kv_cache=cache, slots=[0, 1])

    assert cache.lengths.tolist() == [3, 6]
    torch.testing.assert_close(c_prompt, c_alone[:, :2], rtol=0, atol=1e-4)
    torch.testing.assert_close(both[0], c_alone[0, 2:], rtol=0, atol=1e-4)
    torch.testing.assert_close(both[1], b_alone[0, 5:], rtol=0, atol=1e-4)
