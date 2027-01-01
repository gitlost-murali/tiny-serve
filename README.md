# tiny-serve

Building a small LLM inference engine from scratch, one piece at a time, to actually understand what happens between a prompt and a token.

Starting point: a small Qwen3 model in plain PyTorch, checked against Hugging Face outputs at every step.

## Try it

```
uv run tiny-serve generate "Why is the sky blue?" --num-samples 2 --temperature 0.8

uv run tiny-serve serve
curl localhost:8000/generate -H "content-type: application/json" \
  -d '{"prompt": "Why is the sky blue?", "num_samples": 2, "temperature": 0.8}'
```

## Results so far

Qwen3-0.6B in float32. I started on a GTX 1060 6 GB and later moved to an RTX 4090, so every result is measured on both.

| Change | Measured | GTX 1060 | RTX 4090 |
|---|---|---|---|
| KV cache | Time per output token, 489-token prompt | 359 → **37 ms** | 39 → **32 ms** |
| Batching | Tokens/s, 1 prompt vs. 32 together | 29 → **661** | 31 → **957** |
| Continuous batching | Tokens/s, 32 requests of different lengths, 8 at a time | 123 → **139** | 148 → **182** |
| Chunked prefill | Longest wait of running requests when a long prompt joins | 363 → **106 ms** | 72 → **70 ms** |
| Paged KV | Requests running at once with the same memory, on average | 3.5 → **9.8** | 3.5 → **9.8** |

**On the RTX 4090, the GPU mostly waits for the CPU.** One decode step takes about 34 ms, but the GPU is busy for only 5 ms of it. The rest is PyTorch launching about 1,600 small operations one by one. So a step takes about the same time for 1 token or for 489, and everything that saves GPU work gains less than on the GTX 1060:

- The KV cache hardly helps with a prompt this short.
- Chunked prefill doesn't help at all here, it only costs time: the long prompt gets its first token after 557 ms instead of 72 ms. On the GTX 1060 it was 804 ms instead of 363 ms.
- Running more requests in one step is almost free. With paged KV, the whole test finishes 1.9 times faster, and on the GTX 1060 only 1.3 times.

Chapter 07 is about this launch overhead.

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
