"""Plain batching against the engine, with answers of different lengths.

The GPU slows down when it gets hot, so the two take turns, one step each.
Run with: uv run python benchmarks/load.py
"""

import random
import time
from collections.abc import Iterator

from caches import static_cache
from plain import plain_batching

from tiny_serve.engine import InferenceEngine
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer

NUM_REQUESTS = 32
NUM_SLOTS = 8

# Every request has the same prompt, but wants an answer of 10 to 100 tokens
rng = random.Random(0)
answer_lengths = [rng.randint(10, 100) for _ in range(NUM_REQUESTS)]

model = Qwen3ForCausalLM_own.from_hf().to("cuda")
prompt = Qwen3Tokenizer().tokenize("Hello, how are you?")["input_ids"][0].tolist()


def run_plain() -> Iterator[int]:
    """Yield how many requests are done after every step."""
    for i in range(0, NUM_REQUESTS, NUM_SLOTS):
        lengths = answer_lengths[i : i + NUM_SLOTS]
        # Everyone waits for the longest answer
        for step, _ in enumerate(plain_batching(model, prompt, len(lengths), max(lengths)), 1):
            yield i + len(lengths) if step == max(lengths) else i


def run_engine() -> Iterator[int]:
    """Yield how many requests are done after every step."""
    max_len = len(prompt) + max(answer_lengths)
    engine = InferenceEngine(model, static_cache(model, num_slots=NUM_SLOTS, max_len=max_len))
    for length in answer_lengths:
        engine.add_request(prompt, max_new_tokens=length)
    while engine.waiting or engine.running:
        engine.step()
        yield len(engine.answers)
    assert sorted(map(len, engine.answers.values())) == sorted(answer_lengths)


# The first calls are slower because the GPU is still setting up, so don't time them
for _ in plain_batching(model, prompt, batch_size=1, max_new_tokens=5):
    pass

running = {"plain batching": run_plain(), "engine": run_engine()}
totals = dict.fromkeys(running, 0.0)
half_done: dict[str, float] = {}

while running:
    for name, steps in list(running.items()):
        start = time.perf_counter()
        num_done = next(steps, None)
        totals[name] += time.perf_counter() - start
        if num_done is None:
            del running[name]
        elif num_done >= NUM_REQUESTS / 2:
            half_done.setdefault(name, totals[name])

num_tokens = sum(answer_lengths)
print(f"{NUM_REQUESTS} requests, {NUM_SLOTS} at a time, {num_tokens} tokens in total")
for name, total in totals.items():
    print(
        f"{name}: {total:.1f} s, {num_tokens / total:.0f} tokens/s, "
        f"half of the requests done after {half_done[name]:.1f} s"
    )
