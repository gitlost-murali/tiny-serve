# Chunked prefill: who it helps and who it doesn't

## The case it helps

Three requests are running and each gets a new token in every step. Then a long prompt joins, 489 tokens. Before this change, `step` processed the whole prompt in one call and gave the running requests their next token only after that. So the three running requests got nothing for 363 ms. If a person is reading one of those answers, the text freezes.

Now the prompt is cut into chunks of 64 tokens. Each step processes one chunk and then gives every running request its next token:

```
before:  [A: all 489 tokens]                [token for everyone]
now:     [A: 64] [token for everyone] [A: 64] [token for everyone] ...
```

The longest wait of the running requests went from 363 ms to 106 ms.

**Chunked prefill helps requests that are already running when a long prompt joins.** That is the only case we saw it help. If nobody is running, or if all prompts are short, there is no freeze to remove.

## What happened

A is the long prompt. B is a short prompt (14 tokens) that joins right behind A.

| Chunk size | Longest wait of the running requests | First token of A | First token of B |
|---|---|---|---|
| no chunks | 363 ms | 363 ms | 475 ms |
| 256 | 217 ms | 428 ms | 552 ms |
| 128 | 143 ms | 525 ms | 639 ms |
| 64 | 106 ms | 804 ms | 909 ms |
| 32 | 120 ms | 1487 ms | 1595 ms |
| 16 | 140 ms | 3111 ms | 3221 ms |

**A pays for it.** With chunks of 64, A gets its first token after 804 ms instead of 363 ms. A needs 8 steps now, and each of them also has a decode call for the others.

**B is not helped, it waits longer too.** Prefill is still sequential. We finish A's whole prompt before we start with B, so B waits for all of A's chunks and for the decode calls between them.

**Smaller chunks stop helping at about 64.** A call with a few tokens takes almost as long as a call with 64, because the GPU isn't full. So with 32 or 16 the wait stays at 100 ms or more, and A only needs more steps. The small differences between 64, 32 and 16 are probably noise.

128 is also a good choice on this GPU: the running requests wait 37 ms longer than with 64, but A gets its first token 279 ms earlier.

## Why one chunk per step and not one per prompt

If five prompts are waiting to be processed and each gets a chunk in every step, the running requests wait for five chunks. That is the same freeze again. So a step does one chunk in total.

One request per step is a simplification, the real limit is tokens per step. Four prompts of 14 tokens would fit into one chunk of 64 together.

The prompt that came first goes first. Taking turns (A, B, A, B) would help B if B is short. If B is as long as A, A waits almost twice as long and B gains nothing.

## Two things that are easy to get wrong

**Only the last chunk gives a new token.** The model returns logits after every chunk, but before the last one it has only seen part of the prompt. Its next token would be a guess for the middle of the prompt, and we already know what comes there.

**The decode call has to skip a request that is still in the middle of its prompt.** It has no new token yet, so there is nothing to send to the model.

## What if prefill and decode run on different GPUs?

Some servers do this (disaggregated prefill). One GPU only processes prompts and sends the k and v to another GPU, which only decodes. A long prompt can't stop the running requests there, so the main reason for chunks is gone.

Chunks can still be useful on the prefill GPU. They limit how much memory a very long prompt needs in one call, and they make it possible to let a short prompt go first. They can be much bigger, because nobody is waiting for their next token. The price is a second GPU, and the k and v have to travel: about 110 MB for our 489 tokens.

## How this was measured

`uv run python benchmarks/long_prompt.py`, 5 rounds through all chunk sizes. Every number uses the median time of each step over the 5 rounds, so one slow moment doesn't count. The first try ran while the computer was busy with something else and was useless: the same chunk size gave a wait between 177 and 1019 ms.
