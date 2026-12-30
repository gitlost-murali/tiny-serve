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
