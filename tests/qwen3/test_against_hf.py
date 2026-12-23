import pytest
import torch
from transformers import AutoModelForCausalLM

from tiny_serve.qwen3.model import Qwen3ForCausalLM_own, Qwen3Tokenizer, load_weights


@pytest.mark.integration
def test_matches_hf():
    model_id = "Qwen/Qwen3-0.6B"
    input_ids = Qwen3Tokenizer(model_id).tokenize("Hello, how are you?")["input_ids"]

    hf_model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, use_kernels=False
    )
    model = Qwen3ForCausalLM_own()
    load_weights(model, model_id)

    with torch.no_grad():
        hf_outputs = hf_model(input_ids, output_hidden_states=True)
        embeddings = model.embed_tokens(input_ids)
        logits = model(input_ids)

    # hidden_states[0] is what goes into the first decoder layer
    torch.testing.assert_close(embeddings, hf_outputs.hidden_states[0])
    # Fails until the real decoder layers are in place
    torch.testing.assert_close(logits, hf_outputs.logits, rtol=0, atol=1e-3)
