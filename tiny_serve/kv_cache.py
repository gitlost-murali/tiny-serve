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
        # Every layer writes to the same positions, so layer 0 works them out for the whole step
        if layer == 0:
            self._set_write_positions(seats, num_tokens=new_k.shape[2])

        # Indexing like this gives: seats, num_tokens, heads, head_dim
        self.k[layer][self.seat_index, :, self.token_positions] = new_k.transpose(1, 2)
        self.v[layer][self.seat_index, :, self.token_positions] = new_v.transpose(1, 2)

    def read(self, layer: int, total_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the first total_len keys and values of the seats that were just written."""
        seat_index = self.seat_index.squeeze(1)
        return self.k[layer][seat_index, :, :total_len], self.v[layer][seat_index, :, :total_len]

    def _set_write_positions(self, seats: list[int], num_tokens: int) -> None:
        lengths = self.lengths[seats]
        if lengths.max() + num_tokens > self.max_len:
            raise ValueError(f"Seats {seats} with lengths {lengths.tolist()} exceed {self.max_len}")

        seat_index = torch.tensor(seats).unsqueeze(1)  # seats, 1
        token_positions = lengths.unsqueeze(1) + torch.arange(num_tokens)  # seats, num_tokens
        self.seat_index = seat_index.to(self.k.device)
        self.token_positions = token_positions.to(self.k.device)

    def advance(self, seats: list[int], num_tokens: int):
        """Advance the lengths of the given seats by the number of tokens."""
        for seat in seats:
            self.lengths[seat] += num_tokens
