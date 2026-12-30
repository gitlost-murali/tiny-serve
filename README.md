# tiny-serve

Building a small LLM inference engine from scratch, one piece at a time, to actually understand what happens between a prompt and a token.

Starting point: a small Qwen3 model in plain PyTorch, checked against Hugging Face outputs at every step.

## Results so far

Qwen3-0.6B in float32 on a GTX 1060 6 GB.

| Change | Measured | Before | After |
|---|---|---|---|
| KV cache | Time per output token, 489-token prompt | 359 ms | **37 ms** |
| Batching | Tokens/s, 1 prompt vs. 32 together | 29 | **661** |
| Continuous batching | Tokens/s, 32 requests of different lengths, 8 at a time | 123 | **139** |
| Chunked prefill | Longest wait of running requests when a long prompt joins | 363 ms | **106 ms** |
| Paged KV | Requests running at once with the same memory, on average | 3.5 | **9.8** |

Chunked prefill has a price: the long prompt gets its first token after 804 ms instead of 363 ms. With paged KV, almost three times as many requests run at once, but the test finishes only 1.3 times faster, because one long request slows down the whole batch.

Full log and how it is measured: [notes/benchmarks.md](notes/benchmarks.md).

## Plan

| #   | Chapter                                                             | What it teaches                       | Measured by                                       |
|-----|---------------------------------------------------------------------|---------------------------------------|---------------------------------------------------|
| 01 ✅ | Forward pass from scratch (small Qwen3)                             | Architecture                          | Logits and greedy tokens match Hugging Face       |
| 02 ✅ | KV cache + sampling                                                 | Prefill vs. decode                    | Time to first token, time per output token        |
| 03 ✅ | Continuous batching + chunked prefill                               | Scheduling                            | Throughput and latency under load                 |
| 04 ✅ | Paged KV                                                            | Memory management                     | KV memory wasted, max concurrent sequences        |
| 05  | Prefix sharing for G samples per prompt                             | Copy-on-write KV blocks               | Memory saved per group                            |
| 06  | Group-aware scheduling (minimize time until a whole group finishes) | Serving for RL                        | Time until the last sample in a group finishes    |
| 07  | CUDA graphs / torch.compile for decode                              | Launch overhead                       | Decode step time                                  |
| 08a | Weight hot-swap from a trainer                                      | Trainer ↔ generator sync              | Swap time, what happens to in-flight requests     |
| 08b | Delta weight sync (+ what changes with FP8 rollout weights)         | Sparse updates                        | Bytes sent per update                             |
| 09  | Triton kernels → fused ops → maybe a megakernel                     | Kernels                               | Speedup over the PyTorch version                  |
| 10  | MoE serving                                                         | Expert routing, grouped GEMM          | Tokens/s vs. a dense model with the same active parameters, expert load balance |
| 11  | Hybrid linear attention                                             | Recurrent state vs. KV cache          | Memory per sequence at long context, what changes in prefix sharing |
| 12  | Loop-kill in decode                                                 | Catching degenerate generations early | How often loops happen, compute saved             |

Notes and numbers go in each chapter as I go, next to vLLM on the same GPU where the comparison makes sense.
