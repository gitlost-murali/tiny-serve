"""Time generate on the GPU. Run with: uv run python benchmarks/generate.py

TTFT: time to first token. The model reads the whole prompt (prefill).
TPOT: time per output token after the first one (decode).
"""

import time

import torch

from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer

RUNS = 2

model = Qwen3ForCausalLM_own.from_hf().to("cuda")
tokenizer = Qwen3Tokenizer()


def timed_generate(input_ids: torch.LongTensor, max_new_tokens: int) -> tuple[float, int]:
    """Return the best time in seconds and the number of new tokens."""
    times = []
    for _ in range(RUNS):
        # The GPU works in the background, so wait for it before reading the clock
        torch.cuda.synchronize()
        start = time.perf_counter()
        output_ids = model.generate(input_ids, max_new_tokens=max_new_tokens)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    # Count the real tokens, in case generate stops early
    return min(times), output_ids.shape[1] - input_ids.shape[1]


short_prompt = "Hello, how are you?"
long_prompt = "Hello, how are you? " * 80

# The first run is slower because the GPU is still setting up, so don't time it
model.generate(tokenizer.tokenize(short_prompt)["input_ids"].to("cuda"), max_new_tokens=5)

for prompt, max_new_tokens in [(short_prompt, 200), (long_prompt, 20)]:
    input_ids = tokenizer.tokenize(prompt)["input_ids"].to("cuda")

    ttft, _ = timed_generate(input_ids, max_new_tokens=1)
    total, num_new_tokens = timed_generate(input_ids, max_new_tokens=max_new_tokens)
    tpot = (total - ttft) / (num_new_tokens - 1)

    print(
        f"prompt {input_ids.shape[1]}, new {num_new_tokens}: "
        f"TTFT {ttft * 1000:.0f} ms, TPOT {tpot * 1000:.0f} ms, "
        f"total {total:.2f} s, {num_new_tokens / total:.1f} tokens/s"
    )
