# Continuous batching: what I expected and what happened

## What I expected

I expected the engine with `StaticKVCache` to be fast, because new requests don't have to wait until the old ones are done.

Also, if a request is finished, we don't keep running it just because things are batched. We run everything token by token, so we can control things at token level. When a sequence meets the end token or its own max length, we take it out of the active slots, and the next forward call only processes the active ones. This probably saves memory or wasted calls, or helps newer requests.

I had no proper clue what the downsides are or what costs us time.

## What happened

The test is 32 requests with the same short prompt. Each wants between 10 and 100 tokens, and at most 8 run at a time. Plain batching takes them in groups of 8 and waits for the longest answer in each group.

| Version | Total time | Tokens/s | Model calls |
|---|---|---|---|
| Plain batching, old `torch.cat` cache | 14.4 s | 123 | 356 |
| Plain batching, `StaticKVCache` | 14.6 s | 121 | 356 |
| Engine, `StaticKVCache` | 12.7 s | 139 | 285 |

So the new cache alone makes nothing faster. It only makes it possible for a new request to take over a slot while the others keep running. The engine is what uses that, and it was 13% faster than plain batching with the same cache.

**The gain comes from refilling slots.** In plain batching, 38% of the row steps went to requests that were already finished. Leaving those rows out doesn't help much by itself, because on this GPU a step for 1 prompt takes almost as long as a step for 8. It helps because a waiting request can use that row, so we need fewer calls in total. If all requests started together and had the same length, there would be nothing to gain.

**It does not save memory.** A finished request frees its slot for the next one, but the slot stays reserved. Every slot also has room for the longest request we allow, even if it holds a short one. One token takes about 0.23 MB, so a slot for 1000 tokens takes 229 MB from the start. Paged KV, the next chapter, is about this.

## What costs us time

**Prefill runs one prompt at a time.** Prefill is the call where the model processes a whole prompt. Plain batching does it for 8 prompts in one call, so it needs 4 calls for all 32. The engine does it for each prompt alone when a slot becomes free, so it needs 32. Everyone who is already running waits during those calls. Without the extra prefill calls, the engine would need 28% fewer calls than plain batching instead of 20%. Our prompt is very short, so long prompts would make this worse. Chunked prefill makes that wait shorter: [chunked-prefill.md](chunked-prefill.md).

**Slots are empty at the end.** Once nobody is waiting, a free slot stays free. In this test, 62 of the engine's 253 steps ran with at least one empty slot. A server with a steady queue would not have this problem.

**The cache has to find the right place for every token.** With `torch.cat`, a new token always goes at the end. Now every slot can have a different length, so we have to work out a position for each slot and send it to the GPU. Our first version did this again in each of the 28 layers, although the answer is the same for all of them. That made a step about 10 ms slower than with `torch.cat`. Now we do it once per step, and the difference is 2 to 5 ms.

**Reading the cache still copies it.** In every layer, attention gets the k and v of all earlier tokens out of the cache. Picking slots by their numbers makes a copy of them. When all slots are running we could skip the copy, which would save about 2 ms per step. `torch.cat` copies the whole cache in every step too, so this is no worse than before.

**Each engine call is a bit slower.** The engine makes 20% fewer calls but is only 13% faster, because a call takes about 45 ms on average instead of 41 ms. I have not measured why. My guess is that we fetch the new token of every request from the GPU separately, and each fetch makes Python wait.

## The engine is not better at everything

Half of the requests were done after 7.4 s with the engine and after 6.6 s with plain batching. When plain batching finishes its second group, 16 requests are done and nothing else has been started. At that point the engine has spent part of its time on requests that finish later. It wins on the total.

## How this was measured

At first we ran one version after the other. The GPU heated up to 93 °C and slowed down, and the same version took anywhere from 15 to 23 s. For the table above, the versions took turns, one step each, so the heat hit all of them equally. It is still a single run on one small GPU, so the 13% is only a rough number.
