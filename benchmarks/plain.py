"""The simple versions we compare the engine with."""

from collections.abc import Iterator

import torch
from caches import static_cache

from tiny_serve.qwen3.model import Qwen3ForCausalLM_own


@torch.no_grad()
def plain_batching(
    model: Qwen3ForCausalLM_own, prompt: list[int], batch_size: int, max_new_tokens: int
) -> Iterator[list[int]]:
    """Run copies of one prompt together. Yield one new token for each copy after every call."""
    cache = static_cache(model, num_slots=batch_size, max_len=len(prompt) + max_new_tokens)
    slots = list(range(batch_size))
    input_ids = torch.tensor([prompt] * batch_size, device=model.device)
    for _ in range(max_new_tokens):
        logits, _ = model(input_ids, cache, slots)
        input_ids = logits[:, -1].argmax(dim=-1, keepdim=True)
        # tolist waits for the GPU, so the time between two yields is the time of one call
        yield input_ids.flatten().tolist()


@torch.no_grad()
def without_kv_cache(
    model: Qwen3ForCausalLM_own, prompt: list[int], max_new_tokens: int
) -> list[int]:
    """Send the full text again for every new token."""
    tokens = list(prompt)
    for _ in range(max_new_tokens):
        # The model needs a cache to run, but every call gets an empty one
        cache = static_cache(model, num_slots=1, max_len=len(tokens))
        logits, _ = model(torch.tensor([tokens], device=model.device), cache, slots=[0])
        tokens.append(int(logits[0, -1].argmax()))
    return tokens[len(prompt) :]
