import pytest
import torch

from tiny_serve.kv_cache import SeatKVCache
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

    logits, _ = model(input_ids, kv_cache=[None] * len(model.layers))

    assert logits.shape == (2, 5, VOCAB_SIZE)


def test_lm_head_is_tied_to_embeddings(model):
    assert model.lm_head.weight is model.embed_tokens.weight


def test_attention_with_cache_matches_without():
    attention = Qwen3Attention(input_dim=1024, q_dim=2048, k_dim=1024, v_dim=1024, head_dim=128)
    hidden_states = torch.randn(1, 5, 1024)
    cos, sin = Qwen3RotaryEmbedding()(hidden_states, torch.arange(5).unsqueeze(0))

    with torch.no_grad():
        # All 5 tokens at once
        expected, _ = attention(hidden_states, position_embeddings=(cos, sin))

        # First 4 tokens, then the 5th alone with the cache
        _, kv_cache = attention(hidden_states[:, :4], position_embeddings=(cos[:, :4], sin[:, :4]))
        last, _ = attention(
            hidden_states[:, 4:], position_embeddings=(cos[:, 4:], sin[:, 4:]), kv_cache=kv_cache
        )

    torch.testing.assert_close(last, expected[:, 4:], rtol=0, atol=1e-5)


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


def tiny_cache(num_seats: int = 1) -> SeatKVCache:
    """An empty cache that fits tiny_random_model."""
    return SeatKVCache(num_layers=2, num_seats=num_seats, max_len=8, num_heads=8, head_dim=128)


def test_model_with_cache_matches_without():
    torch.manual_seed(0)
    model = tiny_random_model()
    input_ids = torch.randint(0, 1000, (1, 5))

    with torch.no_grad():
        expected, _ = model(input_ids, kv_cache=[None] * 2)

        # First 4 tokens, then the 5th alone with the cache
        _, kv_cache = model(input_ids[:, :4], kv_cache=[None] * 2)
        last, _ = model(input_ids[:, 4:], kv_cache=kv_cache)

    torch.testing.assert_close(last, expected[:, 4:], rtol=0, atol=1e-5)


def test_generate_matches_loop_without_cache():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompt = torch.randint(0, 1000, (1, 5))

    # The slow way: send the full text again for every new token
    expected = prompt
    with torch.no_grad():
        for _ in range(4):
            logits, _ = model(expected, kv_cache=[None] * 2)
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            expected = torch.cat([expected, next_token], dim=-1)

    assert model.generate(prompt, max_new_tokens=4).tolist() == expected.tolist()


def test_generate_stops_at_end_token():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompt = torch.randint(0, 1000, (1, 5))

    # Nothing stops this one, so it writes all 4 tokens
    fully_generated_text = model.generate(prompt, max_new_tokens=4)

    # Say the 2nd new token is the end token. It should be the last one in the output.
    end_token_id = fully_generated_text[0][6].item()
    stopped = model.generate(prompt, max_new_tokens=4, end_token_id=end_token_id)

    assert stopped.tolist() == fully_generated_text[:, :7].tolist()


def test_padded_batch_matches_each_prompt_alone():
    torch.manual_seed(0)
    model = tiny_random_model()
    short = torch.randint(1, 1000, (1, 3))
    long = torch.randint(1, 1000, (1, 5))

    # Two pads on the left make the short prompt as long as the other one
    pads = torch.zeros((1, 2), dtype=torch.long)
    batch = torch.cat([torch.cat([pads, short], dim=1), long])
    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])  # 0 = pad

    with torch.no_grad():
        short_alone, _ = model(short, kv_cache=[None] * 2)
        long_alone, _ = model(long, kv_cache=[None] * 2)
        together, _ = model(batch, kv_cache=[None] * 2, attention_mask=attention_mask)

    torch.testing.assert_close(together[1:], long_alone, rtol=0, atol=1e-5)
    torch.testing.assert_close(together[:1, 2:], short_alone, rtol=0, atol=1e-5)


def test_generate_padded_batch_matches_each_prompt_alone():
    torch.manual_seed(0)
    model = tiny_random_model()
    short = torch.randint(1, 1000, (1, 3))
    long = torch.randint(1, 1000, (1, 5))

    pads = torch.zeros((1, 2), dtype=torch.long)
    batch = torch.cat([torch.cat([pads, short], dim=1), long])
    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 1]])  # 0 = pad

    short_alone = model.generate(short, max_new_tokens=4)
    long_alone = model.generate(long, max_new_tokens=4)
    together = model.generate(batch, attention_mask=attention_mask, max_new_tokens=4)

    assert together[1].tolist() == long_alone[0].tolist()
    assert together[0, 2:].tolist() == short_alone[0].tolist()


def test_generate_batch_stops_each_prompt_at_its_own_end_token():
    torch.manual_seed(0)
    model = tiny_random_model()
    batch = torch.randint(1, 1000, (2, 5))

    # Nothing stops this one, so both prompts write all 4 tokens
    full = model.generate(batch, max_new_tokens=4)

    # Say the 2nd new token of the first prompt is the end token. The other prompt never writes it.
    end_token_id = full[0, 6].item()
    assert end_token_id not in full[1]
    stopped = model.generate(batch, max_new_tokens=4, end_token_id=end_token_id)

    assert stopped[0].tolist() == full[0, :7].tolist() + [end_token_id] * 2
    assert stopped[1].tolist() == full[1].tolist()


def test_prompt_joins_in_a_used_seat():
    model = tiny_random_model()
    a, b, c = (torch.randint(0, 1000, (1, num_tokens)) for num_tokens in (4, 6, 3))
    cache = tiny_cache(num_seats=2)

    with torch.no_grad():
        b_alone, _ = model(b, kv_cache=tiny_cache(), seats=[0])
        c_alone, _ = model(c, kv_cache=tiny_cache(), seats=[0])

        # A sits in seat 0 and B in seat 1
        model(a, kv_cache=cache, seats=[0])
        model(b[:, :5], kv_cache=cache, seats=[1])

        # A leaves and C takes its seat. A's old tokens are still in there.
        cache.lengths[0] = 0
        c_prompt, _ = model(c[:, :2], kv_cache=cache, seats=[0])

        # C and B get their next token in the same step
        both, _ = model(torch.cat([c[:, 2:], b[:, 5:]]), kv_cache=cache, seats=[0, 1])

    assert cache.lengths.tolist() == [3, 6]
    torch.testing.assert_close(c_prompt, c_alone[:, :2], rtol=0, atol=1e-4)
    torch.testing.assert_close(both[0], c_alone[0, 2:], rtol=0, atol=1e-4)
    torch.testing.assert_close(both[1], b_alone[0, 5:], rtol=0, atol=1e-4)
