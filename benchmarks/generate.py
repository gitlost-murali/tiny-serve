"""Time generate on the GPU. Run with: uv run python benchmarks/generate.py"""

import time

import torch

from tiny_serve.qwen3.model import Qwen3ForCausalLM_own, Qwen3Tokenizer

RUNS = 2

model = Qwen3ForCausalLM_own.from_hf().to("cuda")
input_ids = Qwen3Tokenizer().tokenize("Hello, I am an NPC")["input_ids"].to("cuda")

# a warm up run.
# The first run is slower because the GPU is still setting up, so don't time it
model.generate(input_ids, max_new_tokens=5)

for max_new_tokens in [20, 100, 200]:
    times = []
    for _ in range(RUNS):
        # The GPU works in the background, so wait for it before reading the clock
        torch.cuda.synchronize()
        start = time.perf_counter()
        output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    # Count the real tokens, in case generate stops early
    new_tokens = output_ids.shape[1] - input_ids.shape[1]
    best = min(times)
    print(f"{new_tokens} new tokens: {best:.2f} s, {new_tokens / best:.1f} tokens/s")
