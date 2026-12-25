import pytest
import torch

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

    logits = model(input_ids)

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
        _, cache = attention(hidden_states[:, :4], position_embeddings=(cos[:, :4], sin[:, :4]))
        last, _ = attention(
            hidden_states[:, 4:], position_embeddings=(cos[:, 4:], sin[:, 4:]), cache=cache
        )

    torch.testing.assert_close(last, expected[:, 4:], rtol=0, atol=1e-5)
