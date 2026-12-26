import torch


class SeatKVCache:
    """A KV cache that keeps separate caches for each seat in a batch."""

    def __init__(
        self,
        num_layers: int,
        num_seats: int,
        max_len: int,
        num_heads: int,
        head_dim: int,
        device: torch.device | str = "cpu",
    ):
        self.num_layers = num_layers
        self.num_seats = num_seats
        self.max_len = max_len
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.k = torch.zeros(num_layers, num_seats, num_heads, max_len, head_dim, device=device)
        self.v = torch.zeros(num_layers, num_seats, num_heads, max_len, head_dim, device=device)
        # Stays on the CPU, because Python reads it in every step
        self.lengths = torch.zeros(num_seats, dtype=torch.long)

    def write(self, layer: int, seats: list[int], new_k: torch.Tensor, new_v: torch.Tensor):
        """Write new keys and values for the given seats at the current lengths."""
        for i, seat in enumerate(seats):
            length = self.lengths[seat].item()
            new_len = length + new_k.shape[2]
            if new_len > self.max_len:
                raise ValueError(f"Seat {seat} exceeds max_len {self.max_len}")
            self.k[layer, seat, :, length:new_len] = new_k[i]
            self.v[layer, seat, :, length:new_len] = new_v[i]

    def advance(self, seats: list[int], num_tokens: int):
        """Advance the lengths of the given seats by the number of tokens."""
        for seat in seats:
            self.lengths[seat] += num_tokens
