# Paged KV cache

## A long prompt can hold up everyone behind it

A request starts only if there are enough free blocks for its whole prompt. If the first request in the queue doesn't fit, nobody behind it starts either, even if they would fit.

Here is a case where that hurts. The cache has 20 blocks of 16 tokens, so room for 320 tokens.

- A is running. It has a prompt of 100 tokens and wants 150 new ones.
- B is next, with a prompt of 250 tokens. That needs 16 blocks, but only 13 are free.
- C and D are behind B. They have 14 tokens each and want 10 new ones, so they would fit easily.

We ran this in the engine and counted the steps:

| | A is done | B starts | C is done | D is done |
|---|---|---|---|---|
| Keep the order (what we do) | step 150 | step 151 | step 163 | step 164 |
| Let small requests skip ahead | step 150 | step 151 | step 11 | step 12 |

C and D wait for about 150 steps although there is room for them. At about 40 ms per step that is 6 seconds, for answers that need 10 steps. During that time A runs alone and the GPU is mostly idle.

This is expected. It is called head-of-line blocking.

## Why we keep the order anyway

In this example, letting C and D go first costs B nothing. But if small requests keep coming, each of them takes the blocks that just became free. Then there are never 16 free blocks at the same time, and B may never start.

If we keep the order, nobody new takes blocks while B waits. The running requests finish, their blocks come back, and B starts for sure. So everyone waits longer, but nobody waits forever.

A middle way would be to let small requests skip ahead a few times, and then it is B's turn no matter what. We don't do this yet.

## When the blocks run out in the middle of an answer

We only check the prompt when a request starts, because we don't know how long its answer will be. So the blocks can run out later. Then the engine pauses the newest request: it gives all its blocks back and goes to the front of the queue. Its generated tokens are kept, but their k and v are gone. When it starts again, it has to prefill its prompt and those tokens once more.

We pause the newest one because it has usually done the least work. Also, the oldest request always keeps going this way, so it finishes and gives its blocks back.

### Where this is wasteful

A and B both have almost 1000 tokens in the cache, and no block is free. A's blocks are full, and it needs one more block for its next token.

B is newer, so B is paused and gives back all of its 63 blocks. A takes one of them, and 62 stay empty. If A finishes right after that, B was thrown out for a single step. Now B has to prefill about 1000 tokens again. That is about 0.6 s of work, estimated from the 0.3 s we measured for 489 tokens.

It can't happen in every step, because a request needs a new block only once every 16 tokens. But when it happens to a long request, it is expensive.

### What would be better

- **Take back only the blocks we need.** B would lose one block and compute at most 16 tokens again. But it would keep 62 blocks while it does nothing.
- **Remember what is in the freed blocks.** Giving a block back doesn't erase it. If nobody has used it since, B could take it back with its k and v still in it.
- **Copy B's k and v to CPU memory** and back later. That is about 229 MB each way for 1000 tokens.
- **Keep a few blocks free** when a new request starts, so we run out less often.

The second one is close to chapter 05, where requests with the same prompt share blocks. A paused request could find its own old blocks in the same way. So we leave pausing simple for now and look at this case again after chapter 05.

## What we expected and what happened

The test has 32 requests. Three in four prompts are short (10 to 60 tokens), one in four is long (200 to 400), and every answer has 10 to 100 tokens. Both caches have room for 2048 tokens, about 470 MB. We allow up to 512 tokens per request, so the static cache can only have 4 slots.

| Version | Total time | Tokens/s | Running at once (average / most) | Part of the memory in use | Pauses |
|---|---|---|---|---|---|
| `StaticKVCache`, 4 slots | 23.0 s | 72 | 3.5 / 4 | 23% | 0 |
| `PagedKVCache`, 4 slots | 23.6 s | 70 | 3.5 / 4 | 23% | 0 |
| `PagedKVCache`, 32 slots | 17.9 s | 92 | 9.8 / 19 | 55% | 14 |

Every request got the same answer in all three versions.

| Question | Guess before | Measured |
|---|---|---|
| How many requests run at once on average with 32 slots? | 12 | 9.8 |
| How much slower is a paged step with 4 slots each? | 1 to 3 ms | about 1 ms |
| How much faster is the whole run with 32 slots? | 2 times | **1.3 times** |

**The paged cache keeps its promise on memory.** With the same 470 MB, almost three times as many requests run at once. Finding the blocks costs almost nothing.

**But the run is only 1.3 times faster, because one long request slows down everyone.** We expected a step for 12 requests to take about as long as a step for 4. It took more than twice as long. This is one decode step with 12 requests:

| Tokens in the cache | Static | Paged |
|---|---|---|
| all 12 have 50 | 40 ms | 43 ms |
| 11 have 50, one has 400 | 99 ms | 97 ms |
| all 12 have 400 | 99 ms | 103 ms |

`read` returns a rectangle, so every row is as long as the longest request. The short ones are filled up with padding, and we copy it and compute attention over it, although the mask hides it. That's why one long request costs as much as twelve. With 4 slots this hardly shows, because the GPU has room to spare.

So the blocks save memory where we store k and v, but `read` builds the full rectangle again for every layer. vLLM avoids this with attention code that reads the blocks directly.

**Pausing was cheap here.** The 14 pauses added about 400 tokens of prefill to the 3300 we need anyway. With 12 slots instead of 32 there was only one pause and the total time was about the same.

**This test suits the paged cache.** It gains because most requests are much shorter than the 512 tokens we allow. If all requests were close to the limit, both caches would run about the same number.

Run `uv run python benchmarks/paged.py` for the first table. It ran twice on 2026-12-30, and the numbers are the average. The step times come from a small separate test.
