"""The static and the paged cache with the same memory, and requests of different lengths.

The GPU slows down when it gets hot, so the versions take turns, one step each.
Run with: uv run python benchmarks/paged.py
"""

import random
import time
from statistics import mean, median

from caches import paged_cache, static_cache

from tiny_serve.engine import InferenceEngine
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer

NUM_REQUESTS = 32
MAX_LEN = 512  # the longest request we allow, prompt and answer together
CACHE_TOKENS = 4 * MAX_LEN  # about 470 MB
BLOCK_SIZE = 16


class CountingEngine(InferenceEngine):
    num_pauses = 0

    def _pause_newest(self) -> None:
        self.num_pauses += 1
        super()._pause_newest()


model = Qwen3ForCausalLM_own.from_hf().to("cuda")
text = Qwen3Tokenizer().tokenize("Hello, how are you? " * 80)["input_ids"][0].tolist()

# Most prompts are short, one in four is long. Every answer has 10 to 100 tokens.
rng = random.Random(0)
requests: list[tuple[list[int], int]] = []
for i in range(NUM_REQUESTS):
    prompt_len = rng.randint(200, 400) if i % 4 == 3 else rng.randint(10, 60)
    requests.append((text[:prompt_len], rng.randint(10, 100)))

num_blocks = CACHE_TOKENS // BLOCK_SIZE
engines = {
    "static, 4 slots": CountingEngine(model, static_cache(model, 4, MAX_LEN)),
    "paged, 4 slots": CountingEngine(model, paged_cache(model, 4, num_blocks, BLOCK_SIZE)),
    "paged, 32 slots": CountingEngine(model, paged_cache(model, 32, num_blocks, BLOCK_SIZE)),
}

# The first calls are slower because the GPU is still setting up, so don't time them
for engine in engines.values():
    engine.add_request(text[:100], max_new_tokens=5)
    engine.run()
    engine.answers.clear()

request_ids = {
    name: [engine.add_request(prompt, max_new_tokens=n) for prompt, n in requests]
    for name, engine in engines.items()
}
step_times: dict[str, list[float]] = {name: [] for name in engines}
num_running: dict[str, list[int]] = {name: [] for name in engines}
tokens_cached: dict[str, list[int]] = {name: [] for name in engines}

while any(engine.waiting or engine.running for engine in engines.values()):
    for name, engine in engines.items():
        if not (engine.waiting or engine.running):
            continue
        start = time.perf_counter()
        engine.step()
        step_times[name].append(time.perf_counter() - start)
        num_running[name].append(len(engine.running))
        tokens_cached[name].append(int(engine.kv_cache.lengths.sum()))

num_tokens = sum(n for _, n in requests)
print(f"{NUM_REQUESTS} requests, {num_tokens} new tokens, room for {CACHE_TOKENS} tokens")
for name, engine in engines.items():
    total = sum(step_times[name])
    print(
        f"{name}: {total:.1f} s, {num_tokens / total:.0f} tokens/s, {len(step_times[name])} steps, "
        f"{median(step_times[name]) * 1000:.0f} ms per step, "
        f"running {mean(num_running[name]):.1f} on average and {max(num_running[name])} at most, "
        f"{mean(tokens_cached[name]) / CACHE_TOKENS:.0%} of the memory used, "
        f"{engine.num_pauses} pauses"
    )

expected = [engines["static, 4 slots"].answers[i] for i in request_ids["static, 4 slots"]]
for name, engine in engines.items():
    same = sum(engine.answers[i] == e for i, e in zip(request_ids[name], expected, strict=True))
    print(f"{name}: {same} of {NUM_REQUESTS} answers are the same as with the static cache")
