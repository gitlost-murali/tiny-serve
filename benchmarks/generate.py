"""Time one prompt at a time on the GPU. Run with: uv run python benchmarks/generate.py

TTFT: time to first token. The model reads the whole prompt (prefill).
TPOT: time per output token after the first one (decode).
"""

import time

from caches import static_cache

from tiny_serve.engine import InferenceEngine
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer

RUNS = 2

model = Qwen3ForCausalLM_own.from_hf().to("cuda")
tokenizer = Qwen3Tokenizer()


def timed_run(prompt: list[int], max_new_tokens: int) -> float:
    """Return the best time in seconds."""
    times = []
    for _ in range(RUNS):
        cache = static_cache(model, num_slots=1, max_len=len(prompt) + max_new_tokens)
        engine = InferenceEngine(model, cache)
        engine.add_request(prompt, max_new_tokens=max_new_tokens)
        # The engine reads every token back from the GPU, so the GPU is done when run returns
        start = time.perf_counter()
        engine.run()
        times.append(time.perf_counter() - start)
    return min(times)


short_prompt = "Hello, how are you?"
long_prompt = "Hello, how are you? " * 80

# The first run is slower because the GPU is still setting up, so don't time it
timed_run(tokenizer.tokenize(short_prompt)["input_ids"][0].tolist(), max_new_tokens=5)

for text, num_new_tokens in [(short_prompt, 200), (long_prompt, 20)]:
    prompt = tokenizer.tokenize(text)["input_ids"][0].tolist()

    ttft = timed_run(prompt, max_new_tokens=1)
    total = timed_run(prompt, max_new_tokens=num_new_tokens)
    tpot = (total - ttft) / (num_new_tokens - 1)

    print(
        f"prompt {len(prompt)}, new {num_new_tokens}: "
        f"TTFT {ttft * 1000:.0f} ms, TPOT {tpot * 1000:.0f} ms, "
        f"total {total:.2f} s, {num_new_tokens / total:.1f} tokens/s"
    )
