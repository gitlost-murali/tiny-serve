# tiny-serve

Building a small LLM inference engine from scratch, one piece at a time, to actually understand what happens between a prompt and a token.

Starting point: a small Qwen3 model in plain PyTorch, checked against Hugging Face outputs at every step.

## Plan

| #   | Chapter                                                             | What it teaches                       | Measured by                                       |
|-----|---------------------------------------------------------------------|---------------------------------------|---------------------------------------------------|
| 01  | Forward pass from scratch (small Qwen3)                             | Architecture                          | Logits and greedy tokens match Hugging Face       |
| 02  | KV cache + sampling                                                 | Prefill vs. decode                    | Time to first token, time per output token        |
| 03  | Continuous batching + chunked prefill                               | Scheduling                            | Throughput and latency under load                 |
| 04  | Loop-kill in decode                                                 | Catching degenerate generations early | How often loops happen, compute saved             |
| 05  | Paged KV                                                            | Memory management                     | KV memory wasted, max concurrent sequences        |
| 06  | Prefix sharing for G samples per prompt                             | Copy-on-write KV blocks               | Memory saved per group                            |
| 07  | Group-aware scheduling (minimize time until a whole group finishes) | Serving for RL                        | Time until the last sample in a group finishes    |
| 08  | CUDA graphs / torch.compile for decode                              | Launch overhead                       | Decode step time                                  |
| 09a | Weight hot-swap from a trainer                                      | Trainer ↔ generator sync              | Swap time, what happens to in-flight requests     |
| 09b | Delta weight sync (+ what changes with FP8 rollout weights)         | Sparse updates                        | Bytes sent per update                             |
| 10  | Triton kernels → fused ops → maybe a megakernel                     | Kernels                               | Speedup over the PyTorch version                  |
| 11  | MoE serving                                                         | Expert routing, grouped GEMM          | Tokens/s vs. a dense model with the same active parameters, expert load balance |
| 12  | Hybrid linear attention                                             | Recurrent state vs. KV cache          | Memory per sequence at long context, what changes in prefix sharing |

Notes and numbers go in each chapter as I go, next to vLLM on the same GPU where the comparison makes sense.
