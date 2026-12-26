"""Time generate with more and more prompts together. Run with: uv run python benchmarks/batch.py"""

import time

import torch

from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer

BATCH_SIZES = [1, 2, 4, 8, 16, 32]
ROUNDS = 3
NEW_TOKENS = 50

model = Qwen3ForCausalLM_own.from_hf().to("cuda")
prompt = Qwen3Tokenizer().tokenize("Hello, how are you?")["input_ids"].to("cuda")


def timed_generate(input_ids: torch.Tensor, max_new_tokens: int) -> float:
    """Return the time in seconds."""
    # The GPU works in the background, so wait for it before reading the clock
    torch.cuda.synchronize()
    start = time.perf_counter()
    model.generate(input_ids, max_new_tokens=max_new_tokens)
    torch.cuda.synchronize()
    return time.perf_counter() - start


model.generate(prompt, max_new_tokens=5)

ttfts: dict[int, list[float]] = {size: [] for size in BATCH_SIZES}
totals: dict[int, list[float]] = {size: [] for size in BATCH_SIZES}

for _ in range(ROUNDS):
    for size in BATCH_SIZES:
        batch = prompt.repeat(size, 1)
        ttfts[size].append(timed_generate(batch, max_new_tokens=1))
        totals[size].append(timed_generate(batch, max_new_tokens=NEW_TOKENS))

for size in BATCH_SIZES:
    ttft, total = min(ttfts[size]), min(totals[size])
    tpot = (total - ttft) / (NEW_TOKENS - 1)
    print(
        f"batch {size}: TTFT {ttft * 1000:.0f} ms, TPOT {tpot * 1000:.0f} ms, "
        f"{size * NEW_TOKENS / total:.1f} tokens/s for all prompts together, "
        f"all rounds {[round(t, 2) for t in totals[size]]} s"
    )
