"""Plain batching against the engine, with answers of different lengths.

Run with: uv run python benchmarks/load.py
"""

import random
import time
from statistics import median

import torch

from tiny_serve.engine import InferenceEngine
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer

NUM_REQUESTS = 32
NUM_SEATS = 8
ROUNDS = 2

# Every request has the same prompt, but wants an answer of 10 to 100 tokens
rng = random.Random(0)
answer_lengths = [rng.randint(10, 100) for _ in range(NUM_REQUESTS)]

model = Qwen3ForCausalLM_own.from_hf().to("cuda")
prompt = Qwen3Tokenizer().tokenize("Hello, how are you?")["input_ids"][0].tolist()


def plain_batching() -> list[float]:
    """Return when each request finished, in seconds from the start."""
    finished = []
    start = time.perf_counter()
    for i in range(0, NUM_REQUESTS, NUM_SEATS):
        lengths = answer_lengths[i : i + NUM_SEATS]
        batch = torch.tensor([prompt] * len(lengths), device=model.device)
        # Everyone waits for the longest answer. tolist waits for the GPU.
        model.generate(batch, max_new_tokens=max(lengths)).tolist()
        finished += [time.perf_counter() - start] * len(lengths)
    return finished


def engine() -> list[float]:
    """Return when each request finished, in seconds from the start."""
    finished: list[float] = []
    start = time.perf_counter()
    engine = InferenceEngine(model, num_seats=NUM_SEATS, max_len=len(prompt) + max(answer_lengths))
    for length in answer_lengths:
        engine.add_request(prompt, max_new_tokens=length)
    while engine.waiting or engine.running:
        engine.step()
        num_new = len(engine.answers) - len(finished)
        finished += [time.perf_counter() - start] * num_new
    assert sorted(map(len, engine.answers.values())) == sorted(answer_lengths)
    return finished


model.generate(torch.tensor([prompt], device=model.device), max_new_tokens=5)

print(f"{NUM_REQUESTS} requests, {NUM_SEATS} at a time, {sum(answer_lengths)} tokens in total")
for _ in range(ROUNDS):
    for name, run in (("plain batching", plain_batching), ("engine", engine)):
        finished = run()
        total = max(finished)
        print(
            f"{name}: {total:.1f} s, {sum(answer_lengths) / total:.0f} tokens/s, "
            f"half of the requests done after {median(finished):.1f} s"
        )
