"""A long prompt joins while others are running. How long do they wait for their next token?

Three requests are running. Then a long prompt joins, and a short one right behind it.
Run with: uv run python benchmarks/long_prompt.py
"""

import time
from statistics import median

from caches import static_cache

from tiny_serve.engine import InferenceEngine
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer

CHUNK_SIZES = [512, 256, 128, 64, 32, 16]  # 512 is longer than the prompt, so no chunks
ROUNDS = 5
NUM_RUNNING = 3
LONG_SLOT, SHORT_SLOT = 3, 4

model = Qwen3ForCausalLM_own.from_hf().to("cuda")
tokenizer = Qwen3Tokenizer()
short_prompt = tokenizer.tokenize("Hello, how are you?")["input_ids"][0].tolist()
long_prompt = tokenizer.tokenize("Hello, how are you? " * 80)["input_ids"][0].tolist()


def measure(chunk_size: int) -> tuple[list[float], int, int]:
    """Return the time of every step after the long prompt joins, in seconds.

    Also return how many steps it took until the long and the short prompt had their first token.
    """
    cache = static_cache(model, num_slots=5, max_len=len(long_prompt) + 60)
    engine = InferenceEngine(model, cache, chunk_size=chunk_size)
    for _ in range(NUM_RUNNING):
        engine.add_request(short_prompt, max_new_tokens=60)
    for _ in range(NUM_RUNNING):  # one chunk per step, so one prompt per step
        engine.step()

    engine.add_request(long_prompt, max_new_tokens=60)
    engine.add_request(short_prompt, max_new_tokens=60)
    step_times: list[float] = []
    first_token: dict[int, int] = {}
    while len(first_token) < 2:
        start = time.perf_counter()
        engine.step()  # gives every running request one token
        step_times.append(time.perf_counter() - start)
        for slot in (LONG_SLOT, SHORT_SLOT):
            if engine.running[slot].generated_tokens:
                first_token.setdefault(slot, len(step_times))
    return step_times, first_token[LONG_SLOT], first_token[SHORT_SLOT]


# The first run is slower because the GPU is still setting up, so don't time it
measure(chunk_size=64)

# Go through all sizes in every round, so a hot GPU slows all of them down
rounds = [{size: measure(size) for size in CHUNK_SIZES} for _ in range(ROUNDS)]

print(f"Long prompt {len(long_prompt)} tokens, short prompt {len(short_prompt)}")
for size in CHUNK_SIZES:
    # Step 1 of every round does the same work, and so on. The median ignores a round that was slow.
    all_times = [one_round[size][0] for one_round in rounds]
    steps = [median(times) * 1000 for times in zip(*all_times, strict=True)]
    _, long_steps, short_steps = rounds[0][size]
    print(
        f"chunk {size}: longest wait {max(steps):.0f} ms, "
        f"first token of the long prompt {sum(steps[:long_steps]):.0f} ms, "
        f"of the short one {sum(steps[:short_steps]):.0f} ms, "
        f"longest wait per round {[round(max(times) * 1000) for times in all_times]}"
    )
