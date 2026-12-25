# Sampling: top-p

## What it does

Top-p keeps the most likely tokens until their probabilities add up to `p`. It drops the rest, so we
can never pick a very unlikely token.

With `top_p = 0.8`:

```
mat 0.644    sofa 0.237    roof 0.087    moon 0.032

mat                 0.644    not 0.8 yet, keep going
mat + sofa          0.881    reached 0.8, stop
```

We keep mat and sofa. We drop roof and moon.

## Why not just top-k?

Top-k always keeps the same number of tokens. Top-p keeps few when the model is sure and many when it
is not. Two made-up examples with `top_p = 0.9`:

```
"The capital of France is"    Paris 0.95, the 0.02, a 0.01, ...               keeps 1 token
"My favourite food is"        pizza 0.2, pasta 0.2, rice 0.2, sushi 0.2,
                              soup 0.15, ...                                  keeps 5 tokens
```

Top-k with `k = 5` would also keep 5 tokens for the France sentence, and 4 of them are bad.

## When we do it

After the softmax and before the pick:

```
logits -> temperature -> top-k -> softmax -> top-p -> multinomial
```

Top-p adds up probabilities, and those only exist after the softmax. Top-k only needs to know which
scores are biggest, so it can run before it.

We can use both together. Qwen3-0.6B's own default settings are temperature 0.6, top-k 20 and
top-p 0.95. With temperature 0 we skip all of this, because we just take the best token.

## How we do it

The model gives the tokens in token id order, not from best to worst:

```
token id     0       1       2       3
word         moon    mat     roof    sofa
probs        0.032   0.644   0.087   0.237
```

**1. Sort from high to low.** Also remember which token id each one came from.

**2. Add them up from left to right.** This is `cumsum`.

**3. For each token, look at the total before it.** That is the cumsum minus its own probability.

**4. Keep the token if the total before it is less than `p`.** Set the others to 0.

```
word                mat     sofa    roof    moon
token id            1       3       2       0
sorted probs        0.644   0.237   0.087   0.032
cumsum              0.644   0.881   0.968   1.000
total before it     0       0.644   0.881   0.968
less than 0.8?      yes     yes     no      no
result              0.644   0.237   0       0
```

**5. Put them back in token id order.** This is `scatter`, using the token ids from step 1.

```
token id     0       1       2       3
word         moon    mat     roof    sofa
probs        0       0.644   0       0.237
```

**6. Pick with `multinomial`.** The numbers now add up to 0.881 instead of 1. That is fine, because
`multinomial` only looks at how big they are compared to each other. mat is picked 73.1% of the time
(0.644 / 0.881) and sofa 26.9%.

## Things to remember

- **Use the total before the token, not the cumsum.** sofa's cumsum is 0.881, which is over 0.8. If we
  checked that, we would drop sofa and stop at 0.644, before reaching 0.8.
- **The best token always stays.** The total before it is 0.
- **Don't skip step 5.** `multinomial` returns a position, and we use that position as the token id. In
  the sorted list, mat is at position 0, but token id 0 is moon.
- **Dropped tokens get 0 here, but `-inf` in top-k.** Top-k works on scores before the softmax, and the
  softmax turns `-inf` into 0. Top-p works on probabilities, so we write 0 directly.
