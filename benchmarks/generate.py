"""Time one prompt at a time on the GPU. Run with: uv run python benchmarks/generate.py

TTFT: time to first token. The model reads the whole prompt (prefill).
TPOT: time per output token after the first one (decode).
"""

import time
from collections.abc import Callable

from caches import static_cache
from plain import without_kv_cache

from tiny_serve.engine import InferenceEngine
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer

RUNS = 2

model = Qwen3ForCausalLM_own.from_hf().to("cuda")
tokenizer = Qwen3Tokenizer()


def with_kv_cache(prompt: list[int], max_new_tokens: int) -> list[int]:
    cache = static_cache(model, num_slots=1, max_len=len(prompt) + max_new_tokens)
    engine = InferenceEngine(model, cache)
    request_id = engine.add_request(prompt, max_new_tokens=max_new_tokens)
    return engine.run()[request_id]


def without(prompt: list[int], max_new_tokens: int) -> list[int]:
    return without_kv_cache(model, prompt, max_new_tokens)


def timed_run(
    version: Callable[[list[int], int], list[int]], prompt: list[int], max_new_tokens: int
) -> float:
    """Return the best time in seconds."""
    times = []
    for _ in range(RUNS):
        # Every token is read back from the GPU, so the GPU is done when the call returns
        start = time.perf_counter()
        version(prompt, max_new_tokens)
        times.append(time.perf_counter() - start)
    return min(times)


short_prompt = "Hello, how are you?"
long_prompt = "Hello, how are you? " * 80

versions = {"without KV cache": without, "with KV cache": with_kv_cache}

# The first run is slower because the GPU is still setting up, so don't time it
for version in versions.values():
    version(tokenizer.tokenize(short_prompt)["input_ids"][0].tolist(), 5)

for text, num_new_tokens in [(short_prompt, 200), (long_prompt, 20)]:
    prompt = tokenizer.tokenize(text)["input_ids"][0].tolist()
    for name, version in versions.items():
        ttft = timed_run(version, prompt, max_new_tokens=1)
        total = timed_run(version, prompt, max_new_tokens=num_new_tokens)
        tpot = (total - ttft) / (num_new_tokens - 1)

        print(
            f"{name}, prompt {len(prompt)}, new {num_new_tokens}: "
            f"TTFT {ttft * 1000:.0f} ms, TPOT {tpot * 1000:.1f} ms, "
            f"total {total:.2f} s, {num_new_tokens / total:.1f} tokens/s"
        )
