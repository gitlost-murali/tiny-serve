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
