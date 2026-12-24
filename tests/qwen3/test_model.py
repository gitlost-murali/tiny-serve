import pytest
import torch

from tiny_serve.qwen3.model import Qwen3ForCausalLM_own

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
