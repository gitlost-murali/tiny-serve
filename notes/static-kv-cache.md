Alright, Our current KV cache is dynamic

```
    def update(self, new_k: torch.Tensor, new_v: torch.Tensor) -> None:
        """Append new key and value tensors to the cache."""
        self.k = torch.cat([self.k, new_k], dim=2)  # along token dim
        self.v = torch.cat([self.v, new_v], dim=2)

```

We grow it with `torch.cat`, and `torch.cat` cannot extend a tensor in place. It allocates a new tensor that is one column wider, copies the whole old cache into it, and then adds the new column.

This is wasteful. With 1000 tokens cached for one prompt, we copy about 229 MB in every step just to add 0.2 MB. But the copying only makes us slower. The bigger problem is that the cache is a single tensor, so all prompts in the batch are forced to have the same length.

### One shared length makes it hard to leave or join

Suppose prompt A has 3 tokens and prompt B has 5. To put them in one tensor, we pad "A" with 2 fillers on the left. That works as long as they start together. Now "A" finishes its answer while "B" is still going, and a third prompt, C, is waiting.

A is done, but its row keeps growing. When B gets a new token, torch.cat adds one column to the whole tensor, and a column needs a value in every row. So we feed A an end token, compute its k and v, and store them, even though nobody will ever use them.

It would be better to give A's row to C right away, which is what continuous batching does. We could even do that with the cache we have. C has 2 tokens and the row is 7 long, so we put 5 pads in front of C and write it over A's row. The mask hides the pads, and C gets the correct answer.

For one swap this is fine. The trouble starts when the server keeps running. As long as somebody is always running, `torch.cat` adds a column in every step. After 1000 more steps the tensor is 1007 columns wide, so a new prompt with 2 tokens needs 1005 pads, even if the prompts that made it that wide left long ago. The cache takes more and more memory until we run out. And if a newcomer is longer than the current width, we have to pad everyone else instead.

### The fix: reserve the space up front

Instead of growing the cache, we allocate it once at full size. Each prompt gets one row with a fixed number of token positions, which we call a slot. When a new token comes in, we write its k and v into the next free position of that slot. Adding a token copies only that token, because the space is already there.

The slots are all the same size, but they no longer need to be equally full. That means we have to remember how many positions of each slot are in use, so we store one number per slot: its length. The length also tells us where to write next. If a slot has length 4, positions 0 to 3 are taken and the next token goes into position 4.

When A finishes, we set the length of its slot to 0, and the slot is free. We don't even have to erase A's numbers because C simply writes over them. If C is shorter than A, some of A's old numbers are still there after C's last token, but the mask hides every position past C's length. B doesn't notice any of this. C starts at position 0 without pads, and that stays true however long the server has been running.
