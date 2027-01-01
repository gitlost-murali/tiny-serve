# Benchmark log

One row per change, so we can see what each one gave us.

Run `uv run python benchmarks/generate.py` and add a row to both tables.

- **TTFT**: time to first token. The model reads the whole prompt.
- **TPOT**: time per output token after the first one.
- **Total**: time for the whole answer.

Setup: Qwen3-0.6B, GTX 1060 6 GB, one prompt at a time, greedy. All chapters up to 04 were measured again on an RTX 4090, see [the end](#all-chapters-again-on-an-rtx-4090).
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

### Static cache instead of torch.cat

2026-12-27. The old cache grew with `torch.cat`. The new one gives each prompt a slot with a fixed number of token positions, so a new prompt can take over a slot in the middle of a run.

This only measures the cost of the new cache. All prompts are the same and finish together, so no slot ever becomes free. The gain should come with the scheduler, when requests have different lengths.

The computer was slower than the day before, so both versions ran in turns in the same run (best of 3 rounds, 30 new tokens). Compare the columns here with each other, not with the table above.

TPOT:

| Prompts | `torch.cat` | Static cache |
|---|---|---|
| 1 | 43 ms | 50 ms |
| 2 | 31 ms | 51 ms |
| 4 | 42 ms | 51 ms |
| 8 | 40 ms | 56 ms |
| 16 | 41 ms | 51 ms |
| 32 | 45 ms | 55 ms |

The static cache was about 10 ms per step slower, because every layer worked out the token positions again and sent them to the GPU.

2026-12-28. Now this happens once per step, and the difference is 2 to 5 ms. Both versions took turns on every step (median of 75 steps):

| Prompts | `torch.cat` | Static cache |
|---|---|---|
| 1 | 38 ms | 41 ms |
| 8 | 45 ms | 47 ms |
| 32 | 52 ms | 57 ms |

### Continuous batching

2026-12-28. 32 requests with answers of 10 to 100 tokens, 8 at a time. The versions took turns, one step each. Run `uv run python benchmarks/load.py` to compare the last two rows again.

| Version | Total | Tokens/s |
|---|---|---|
| Plain batching, `torch.cat` | 14.4 s | 123 |
| Plain batching, static cache | 14.6 s | 121 |
| Engine, static cache | 12.7 s | 139 |

What we expected and what costs us time: [continuous-batching.md](continuous-batching.md).

### Chunked prefill

2026-12-28. Three requests are running when a 489-token prompt joins. Run `uv run python benchmarks/long_prompt.py`.

| Chunk size | Longest wait of the running requests | First token of the long prompt |
|---|---|---|
| no chunks | 363 ms | 363 ms |
| 128 | 143 ms | 525 ms |
| 64 | 106 ms | 804 ms |

All chunk sizes and who this helps: [chunked-prefill.md](chunked-prefill.md).

### Paged KV

2026-12-30. 32 short and long requests, both caches with room for 2048 tokens. Run `uv run python benchmarks/paged.py`.

| Version | Total | Tokens/s | Requests running at once, on average |
|---|---|---|---|
| Static cache, 4 slots | 23.0 s | 72 | 3.5 |
| Paged cache, 32 slots | 17.9 s | 92 | 9.8 |

Why it is not three times faster: [paged-kv.md](paged-kv.md).

## All chapters again on an RTX 4090

2027-01-01. We moved from the GTX 1060 to a machine with RTX 4090 GPUs, so don't compare these numbers directly with the ones above. Every script ran twice, each time on a different GPU. The numbers are the average. Nearly all of them were within 5% of each other.

### One prompt at a time

`benchmarks/generate.py` now also measures the version without a KV cache.

| Prompt | New tokens | Version | TTFT | TPOT | Total |
|---|---|---|---|---|---|
| 14 | 200 | no KV cache | 34 ms | 35 ms | 7.05 s |
| 14 | 200 | KV cache | 35 ms | 32 ms | 6.42 s |
| 489 | 20 | no KV cache | 38 ms | 39 ms | 0.79 s |
| 489 | 20 | KV cache | 273 ms | 32 ms | 0.87 s |

With the long prompt, the version with the KV cache is slower in total. The engine reads the prompt in 8 chunks of 64 tokens, and each chunk takes as long as the whole prompt in one call. 20 new tokens are not enough to make up for that.

### Many prompts together, 50 new tokens

| Prompts | TTFT | TPOT | Tokens/s, all prompts together |
|---|---|---|---|
| 1 | 34 ms | 32 ms | 31 |
| 2 | 34 ms | 32 ms | 62 |
| 4 | 34 ms | 33 ms | 121 |
| 8 | 35 ms | 33 ms | 243 |
| 16 | 36 ms | 33 ms | 480 |
| 32 | 37 ms | 34 ms | 957 |

### Continuous batching

| Version | Total | Tokens/s |
|---|---|---|
| Plain batching, static cache | 12.0 s | 148 |
| Engine, static cache | 9.8 s | 182 |

### Chunked prefill

| Chunk size | Longest wait of the running requests | First token of the long prompt |
|---|---|---|
| no chunks | 72 ms | 72 ms |
| 128 | 70 ms | 280 ms |
| 64 | 70 ms | 557 ms |

On this GPU, chunks make the long prompt slower and help nobody. They would pay off again with much longer prompts, or once a step has less overhead.

### Paged KV

| Version | Total | Tokens/s | Requests running at once, on average |
|---|---|---|---|
| Static cache, 4 slots | 18.0 s | 92 | 3.5 |
| Paged cache, 4 slots | 18.5 s | 90 | 3.5 |
| Paged cache, 32 slots | 9.7 s | 171 | 9.8 |

### Why almost every step takes the same time

One model call, measured on its own (median of 15 calls, GPU time from the PyTorch profiler):

| Requests x tokens | Whole call | CPU is launching work | GPU is busy | GPU operations |
|---|---|---|---|---|
| 1 x 1 | 35 ms | 34 ms | 5 ms | 1,616 |
| 32 x 1 | 44 ms | 44 ms | 11 ms | 1,814 |
| 1 x 64 | 42 ms | 41 ms | 8 ms | 1,840 |
| 1 x 489 | 47 ms | 43 ms | 27 ms | 1,896 |

The CPU launches every small operation on its own, and that takes longer than the GPU needs to run it. So the GPU waits most of the time. Small steps on the GTX 1060 took about as long (34 ms for one prompt), so it probably had the same problem there. But with more tokens the GPU itself became the limit, which I don't see here yet.

These calls also set up a new cache each time with room for 600 tokens, so they are a bit slower than the steps in the tables above.
