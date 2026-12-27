# Benchmark log

One row per change, so we can see what each one gave us.

Run `uv run python benchmarks/generate.py` and add a row to both tables.

- **TTFT**: time to first token. The model reads the whole prompt.
- **TPOT**: time per output token after the first one.
- **Total**: time for the whole answer.

Setup: Qwen3-0.6B, GTX 1060 6 GB, one prompt at a time, greedy.
Numbers move by 10-20% between runs, so ignore small changes.

## Short prompt (14 tokens), 200 new tokens

| Date | Change | TTFT | TPOT | Total | Tokens/s |
|---|---|---|---|---|---|
| 2026-12-24 | Baseline: float32, no KV cache | 42 ms | 102 ms | 20.38 s | 9.8 |
| 2026-12-25 | KV cache | 44 ms | 38 ms | 7.51 s | 26.6 |

## Long prompt (489 tokens), 20 new tokens

| Date | Change | TTFT | TPOT | Total | Tokens/s |
|---|---|---|---|---|---|
| 2026-12-24 | Baseline: float32, no KV cache | 338 ms | 359 ms | 7.16 s | 2.8 |
| 2026-12-25 | KV cache | 307 ms | 37 ms | 1.01 s | 19.8 |

## Many prompts together (14 tokens each), 50 new tokens

Plain batching: the same prompt copied N times, 2026-12-26. Run `uv run python benchmarks/batch.py`.

| Prompts | TTFT | TPOT | Tokens/s, all prompts together |
|---|---|---|---|
| 1 | 35 ms | 34 ms | 29 |
| 2 | 37 ms | 33 ms | 61 |
| 4 | 42 ms | 33 ms | 121 |
| 8 | 80 ms | 33 ms | 236 |
| 16 | 131 ms | 35 ms | 431 |
| 32 | 251 ms | 44 ms | 661 |

One step takes about the same time for 1 or 16 prompts. At 32 it starts to get slower.

TTFT grows much sooner than TPOT. The first step reads the whole prompt of every prompt: 32 prompts x 14 tokens = 448 tokens in one pass. Later steps read only one new token per prompt, so 32 tokens.

448 tokens here take 251 ms. The long prompt above (489 tokens, one prompt) takes 307 ms. So the GPU only cares about how many tokens are in the pass, not how they are split into prompts.

Up to 4 prompts (56 tokens) the GPU has spare room, so TTFT stays near 35 ms. From 8 prompts on it is full, and double the tokens means about double the time.

### Seat cache instead of torch.cat

2026-12-27. The old cache grew with `torch.cat`. The new one gives each prompt a seat with a fixed row of slots, so a new prompt can take over a seat in the middle of a run.

This only measures the cost of the new cache. All prompts are the same and finish together, so no seat ever becomes free. The gain should come with the scheduler, when requests have different lengths.

The computer was slower than the day before, so both versions ran in turns in the same run (best of 3 rounds, 30 new tokens). Compare the columns here with each other, not with the table above.

TPOT:

| Prompts | `torch.cat` | Seats |
|---|---|---|
| 1 | 43 ms | 50 ms |
| 2 | 31 ms | 51 ms |
| 4 | 42 ms | 51 ms |
| 8 | 40 ms | 56 ms |
| 16 | 41 ms | 51 ms |
| 32 | 45 ms | 55 ms |

The seat cache is about 10 ms per step slower. I have not looked for the reason yet.
