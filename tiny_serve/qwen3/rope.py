import torch


# RoPE, copied from HF transformers (models/qwen3/modeling_qwen3.py, Apache 2.0) and trimmed.
class Qwen3RotaryEmbedding(torch.nn.Module):
    """Positions in, cos and sin out. Both have shape (batch, seq_len, head_dim)."""

    def __init__(self, head_dim: int = 128, theta: float = 1_000_000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float) / head_dim))
        self.inv_freq = torch.nn.Buffer(inv_freq, persistent=False)  # not in the checkpoint

    def forward(
        self, hidden_states: torch.Tensor, position_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # hidden_states is only used for its device and dtype
        inv_freq = self.inv_freq.to(device=hidden_states.device, dtype=torch.float)
        freqs = position_ids[..., None].float() * inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(hidden_states.dtype), emb.sin().to(hidden_states.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate q and k, both of shape (batch, heads, seq_len, head_dim)."""
    cos = cos.unsqueeze(1)  # add the heads dimension
    sin = sin.unsqueeze(1)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
