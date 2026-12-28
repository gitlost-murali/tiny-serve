"""Time plain batching with more and more prompts. Run with: uv run python benchmarks/batch.py"""

import time

from plain import plain_batching

from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer

BATCH_SIZES = [1, 2, 4, 8, 16, 32]
ROUNDS = 3
NEW_TOKENS = 50

model = Qwen3ForCausalLM_own.from_hf().to("cuda")
prompt = Qwen3Tokenizer().tokenize("Hello, how are you?")["input_ids"][0].tolist()


def timed_batch(batch_size: int, max_new_tokens: int) -> float:
    """Return the time in seconds."""
    start = time.perf_counter()
    for _ in plain_batching(model, prompt, batch_size, max_new_tokens):
        pass
    return time.perf_counter() - start


timed_batch(batch_size=1, max_new_tokens=5)

ttfts: dict[int, list[float]] = {size: [] for size in BATCH_SIZES}
totals: dict[int, list[float]] = {size: [] for size in BATCH_SIZES}

for _ in range(ROUNDS):
    for size in BATCH_SIZES:
        ttfts[size].append(timed_batch(size, max_new_tokens=1))
        totals[size].append(timed_batch(size, max_new_tokens=NEW_TOKENS))

for size in BATCH_SIZES:
    ttft, total = min(ttfts[size]), min(totals[size])
    tpot = (total - ttft) / (NEW_TOKENS - 1)
    print(
        f"batch {size}: TTFT {ttft * 1000:.0f} ms, TPOT {tpot * 1000:.0f} ms, "
        f"{size * NEW_TOKENS / total:.1f} tokens/s for all prompts together, "
        f"all rounds {[round(t, 2) for t in totals[size]]} s"
    )
