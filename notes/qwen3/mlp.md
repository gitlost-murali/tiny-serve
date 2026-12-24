# The MLP in Qwen3 (SwiGLU)

## What it does

Each decoder layer has an MLP after attention. It works on every token separately: it computes
3072 features from the token's 1024 numbers, decides how much of each feature to let through, and
projects the result back to 1024.

## The formula

$$
\text{out} = W_{down}\,\big(\text{SiLU}(W_{gate}\,x) \odot W_{up}\,x\big)
$$

$\odot$ is element-wise multiplication. In code:

```python
content = up_proj(x)  # 1024 -> 3072: candidate features
gate = silu(gate_proj(x))  # 1024 -> 3072: how much of each feature to keep
out = down_proj(gate * content)  # 3072 -> 1024
```

None of the three linear layers has a bias.

## Why it's built that way

**The gate works like a set of volume knobs**, one per feature, set separately for each token:

```
content = [ 2.0, -1.0,  3.0,  0.5]
gate    = [ 0.0,  1.0,  2.0,  0.1]
product = [ 0.0, -1.0,  6.0,  0.05]
            off   kept  boosted  nearly off
```

**Why not a plain MLP?** In `down(act(up(x)))`, one number decides both a feature's value and
whether it gets through. With a gate, those are two separately learned decisions.

**Why element-wise?** Knob 7 should only affect feature 7. The linear layers before and after the
multiplication already mix features together.

**It isn't a strict 0-to-1 gate.** The original GLU used a sigmoid. SiLU can go well above 1 and
slightly below 0 (to about -0.28), so it can also boost a feature or slightly flip its sign.

The volume knob picture is intuition, not proof. SwiGLU is used mainly because it worked better in
experiments, and the paper that introduced it doesn't offer an explanation.


## References

- [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202) (Shazeer, 2020)
- `Qwen3MLP` in Hugging Face's
  [modeling_qwen3.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)
