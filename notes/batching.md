When processing multiple sequences via batch, we left pad sequences with 0,

for example

```
[[0 0 2 1 3]
 [4 1 8 7 2 ]]
```

We have a parallel attn mask to it

```
[[0 0 1 1 1]
 [1 1 1 1 1]]
```

let's take the first sequence

```
[pad pad a b c]
```

Now, when consider `c`'s attn scores on the seq, we might end with 

```
                 pad   pad    a     b     c
scores            2     1     1     2     3
softmax          0.20  0.07  0.07  0.20  0.46    <- 27% goes to pads
```

We see that softmax probs go to pad token which means pad tokens are considered into weighted average of values. This is not intended as we never want to include padding tokens into computation

```
scores, masked  -inf  -inf    1     2     3
softmax           0     0    0.09  0.24  0.67    <- same as [a b c] alone
```

### How to mask

Do the matmul normally first. Let the padding tokens get some score.


```
                 pad   pad    a     b     c
scores            2     1     1     2     3
softmax          0.20  0.07  0.07  0.20  0.46    <- 27% goes to pads
```

Now, since we anyway use mask for masking future tokens, let's update it to mask padding tokens too.

A token is hidden if it is in the future **or** it is a pad. That is what `|` does. For `a` (1 = hide):

```
              pad  pad   a    b    c
future?        0    0    0    1    1
pad?           1    1    0    0    0
future | pad   1    1    0    1    1     <- a only sees itself
```

The attn mask has it the other way round (1 = real word), so we flip it with `== 0` first.

### Why we get nan

The mask for the whole sequence now looks like this:

```
        pad pad  a   b   c
pad      1   1   1   1   1    <- everything hidden
pad      1   1   1   1   1    <- everything hidden
a        1   1   0   1   1
b        1   1   0   0   1
c        1   1   0   0   0
```

In the pad rows every score is `-inf`. Softmax then computes `0 / 0`, which is `nan`.

The rows of `a`, `b` and `c` are fine in layer 1. But the pads leave layer 1 as `nan`, so their v in
layer 2 is `nan` too. `a` gives them a prob of 0, but `0 * nan` is still `nan`, so `a` breaks as well.

### The fix

Let every token see itself, so no row is fully hidden:

```python
itself = torch.eye(seq_len, dtype=torch.bool)
mask = mask & ~itself
```

`torch.eye` is 1 only on the diagonal. The first pad's row becomes:

```
scores     2    -inf  -inf  -inf  -inf
softmax    1     0     0     0     0
```

The pad's v is now a normal number, and `0 * number` is 0. Nothing changes for `a`, `b` and `c`, because
they could already see themselves.
