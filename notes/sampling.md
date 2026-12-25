# Sampling: temperature

## How it works

The model reads "The cat sat on the" and gives these scores, or logits (made up, to keep it small):

```
mat 4    sofa 3    roof 2    moon 1
```

There are three steps:

```
1. divide by the temperature (here 2):   [2.0, 1.5, 1.0, 0.5]
2. softmax turns that into chances:      [0.455, 0.276, 0.167, 0.102]
3. pick one token using those chances
```

The same scores at other temperatures:

| Token | Temp 0.5 | Temp 1 | Temp 2 |
| ----- | -------- | ------ | ------ |
| mat   | 86.5%    | 64.4%  | 45.5%  |
| sofa  | 11.7%    | 23.7%  | 27.6%  |
| roof  | 1.6%     | 8.7%   | 16.7%  |
| moon  | 0.2%     | 3.2%   | 10.2%  |

Low temperature is safe and repetitive. High temperature is more varied, and makes more mistakes.

## What `torch.multinomial` does

It is a weighted random pick. You give it the chances, and it returns the position of the one it
picked.

Think of a strip where each word owns as many squares as its chance (M = mat, S = sofa, R = roof,
O = moon):

```
MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMSSSSSSSSSSSSSSSSSSSSSSSSRRRRRRRRROOO
```

`multinomial` throws a dart at a random spot on the strip. The word it hits is the pick. "mat" wins
most often because it owns the most squares, but sometimes the dart hits "moon".

```python
probs = torch.tensor([[0.64, 0.24, 0.09, 0.03]])
torch.multinomial(probs, num_samples=1)  # usually [[0]], sometimes [[1]], rarely [[3]]
```

The position is the token id. `num_samples=1` means one dart per row.

Temperature only changes how the strip is divided:

```
T = 0.5  MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMSSSSSSR
T = 1    MMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMMSSSSSSSSSSSSRRRROO
T = 2    MMMMMMMMMMMMMMMMMMMMMMMSSSSSSSSSSSSSSRRRRRRRROOOOO
```

(One letter is 2% here, so moon's 0.2% at T = 0.5 is too small to show.)

At a high temperature, unlikely words own more of the strip, so the dart hits them more often.

## The formula

$$
p_i = \frac{e^{s_i / T}}{\sum_j e^{s_j / T}}
$$

$s_i$ is the score of token $i$, $T$ is the temperature, and $p_i$ is the chance of picking it.
The bottom part adds up all the tokens, so the chances sum to 1.

## Why dividing makes it broader

Compare two tokens. The bottom part is the same for both, so it cancels:

$$
\frac{p_a}{p_b} = e^{(s_a - s_b) / T}
$$

Only the gap between the scores matters, and the temperature shrinks or stretches that gap. "mat"
and "sofa" are 1 apart:

```
T = 0.5:   e^(1 / 0.5) = 7.4    mat is picked 7.4 times as often as sofa
T = 1:     e^(1 / 1)   = 2.7
T = 2:     e^(1 / 2)   = 1.6
```

- **T close to 0:** the gaps become huge, so the top token always wins. This is called greedy.
- **T very big:** the gaps become almost 0, so every token is about equally likely.

The order never changes. The top token stays the most likely one at every temperature.

## What happens in the real model

The real vocabulary has 151,936 tokens, not 4. I gave Qwen3-0.6B "The cat sat on the" and added up
the chances of its 12 best next words ("edge", "window", "floor", ...):

| Temperature | Top 12 words together | All other tokens together |
| ----------- | --------------------- | ------------------------- |
| 0.7         | 81%                   | 19%                       |
| 1           | 52%                   | 48%                       |
| 2           | 5%                    | 95%                       |

Each of the other tokens is very unlikely on its own, but there are so many that together they win.
That is why the text turns into noise at high temperature. Top-k and top-p fix this by cutting off
the unlikely tokens before picking.

## Things to remember in code

- `temperature == 0` needs its own path with `argmax`, because we can't divide by zero.
- Divide before the softmax, not after. Dividing the chances themselves would shrink them all by the
  same amount, so nothing would change.
- Greedy doesn't need a softmax, because the biggest score is also the biggest chance.
