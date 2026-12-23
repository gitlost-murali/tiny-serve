import pytest
import torch
from safetensors.torch import save_file

from tiny_serve.qwen3 import model as qwen3_model
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own, load_weights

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


def test_load_weights_copies_embedding_and_lm_head(tmp_path, monkeypatch):
    # A tiny file with HF's tensor names stands in for the real 1.5 GB download.
    embedding, lm_head = torch.randn(4, 2), torch.randn(4, 2)
    path = tmp_path / "model.safetensors"
    save_file({"model.embed_tokens.weight": embedding, "lm_head.weight": lm_head}, path)
    monkeypatch.setattr(qwen3_model, "hf_hub_download", lambda repo_id, filename: str(path))
    tiny = torch.nn.ModuleDict(
        {"embed_tokens": torch.nn.Embedding(4, 2), "lm_head": torch.nn.Linear(2, 4, bias=False)}
    )

    load_weights(tiny)

    loaded = tiny.state_dict()
    assert torch.equal(loaded["embed_tokens.weight"], embedding)
    assert torch.equal(loaded["lm_head.weight"], lm_head)
