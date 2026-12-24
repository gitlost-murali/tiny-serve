# RMSNorm in Qwen3

## The problem

Each of the 28 layers adds its result to the token's vector. After many layers, the numbers in that
vector can get very big or very small. That makes training unstable.

RMSNorm fixes this. It resizes the vector to a standard size before each block uses it.

## How it works

Take one token with the vector `[3, 4, 0, 0]`.

First, measure how big its numbers typically are. This is the RMS (root mean square):

```
square each number:   [9, 16, 0, 0]
take the mean:        25 / 4 = 6.25
take the square root: 2.5
```

Then divide the vector by that size:

```
[3, 4, 0, 0] / 2.5 = [1.2, 1.6, 0, 0]
```

Now try a vector 100 times bigger, `[300, 400, 0, 0]`. Its RMS is 250, so the result is again
`[1.2, 1.6, 0, 0]`. The size is gone, but 3 to 4 is still 1.2 to 1.6.

## The learned weight

After dividing, each number is multiplied by its own learned weight. This lets the model make some
positions in the vector bigger and others smaller.

### Why the weights start at 1

Multiplying by 1 changes nothing. So at the start of training, RMSNorm only resizes the vector.
Training then moves each weight up or down if that helps.

- **Why not 0?** Every output would be 0. The next block would get no information about the token.
- **Why not random?** Some positions would get bigger and others smaller for no reason.

Linear layers do need random values. If all their rows started the same, they would all learn the
same thing. RMSNorm doesn't have this problem, because each weight handles its own position.

When we load Qwen's trained weights, they replace the ones. The starting value only matters when
training from scratch.

## The formula

$$
\text{out} = \text{weight} \odot \frac{x}{\sqrt{\text{mean}(x^2) + \epsilon}}
$$

$\epsilon$ is a tiny number (0.000001). Without it, a vector of all zeros would mean dividing by zero.

## Things to remember in code

- Each token is resized on its own, so the mean is over the last dimension only.
- Convert to float32 before squaring, then convert back at the end. float16 only goes up to 65,504,
  so squaring 300 overflows. bfloat16 has the range, but is too imprecise for the mean.

## How it differs from LayerNorm

LayerNorm subtracts the mean first, then divides. RMSNorm only divides. That is less work, and
models train about as well with it.

## References

- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) (Zhang and Sennrich, 2019)
- `Qwen3RMSNorm` in Hugging Face's
  [modeling_qwen3.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)
