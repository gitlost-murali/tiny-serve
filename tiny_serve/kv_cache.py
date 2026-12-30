import torch


class StaticKVCache:
    """A KV cache that reserves max_len tokens for each slot up front."""

    def __init__(
        self,
        num_layers: int,
        num_slots: int,
        max_len: int,
        num_heads: int,
        head_dim: int,
        device: torch.device | str = "cpu",
    ):
        self.num_layers = num_layers
        self.num_slots = num_slots
        self.max_len = max_len
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.k = torch.zeros(num_layers, num_slots, num_heads, max_len, head_dim, device=device)
        self.v = torch.zeros(num_layers, num_slots, num_heads, max_len, head_dim, device=device)
        # Stays on the CPU, because Python reads it in every step
        self.lengths = torch.zeros(num_slots, dtype=torch.long)

    def write(self, layer: int, slots: list[int], new_k: torch.Tensor, new_v: torch.Tensor):
        """Write new keys and values for the given slots at the current lengths."""
        # Every layer writes to the same positions, so layer 0 works them out for the whole step
        if layer == 0:
            self._set_write_positions(slots, num_tokens=new_k.shape[2])

        # Indexing like this gives: slots, num_tokens, heads, head_dim
        self.k[layer][self.slot_index, :, self.token_positions] = new_k.transpose(1, 2)
        self.v[layer][self.slot_index, :, self.token_positions] = new_v.transpose(1, 2)

    def read(self, layer: int, total_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the first total_len keys and values of the slots that were just written."""
        slot_index = self.slot_index.squeeze(1)
        return self.k[layer][slot_index, :, :total_len], self.v[layer][slot_index, :, :total_len]

    def _set_write_positions(self, slots: list[int], num_tokens: int) -> None:
        lengths = self.lengths[slots]
        if lengths.max() + num_tokens > self.max_len:
            raise ValueError(f"Slots {slots} with lengths {lengths.tolist()} exceed {self.max_len}")

        slot_index = torch.tensor(slots).unsqueeze(1)  # slots, 1
        token_positions = lengths.unsqueeze(1) + torch.arange(num_tokens)  # slots, num_tokens
        self.slot_index = slot_index.to(self.k.device)
        self.token_positions = token_positions.to(self.k.device)

    def advance(self, slots: list[int], num_tokens: int):
        """Advance the lengths of the given slots by the number of tokens."""
        for slot in slots:
            self.lengths[slot] += num_tokens


class PagedKVCache:
    """A KV cache that gives each slot small blocks of memory as it grows."""

    def __init__(
        self,
        num_layers: int,
        num_slots: int,
        num_blocks: int,
        block_size: int,
        num_heads: int,
        head_dim: int,
        device: torch.device | str = "cpu",
    ):
        self.num_layers = num_layers
        self.num_slots = num_slots
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.k = torch.zeros(num_layers, num_blocks, num_heads, block_size, head_dim, device=device)
        self.v = torch.zeros(num_layers, num_blocks, num_heads, block_size, head_dim, device=device)

        self.free_blocks = list(range(num_blocks))
        self.slot_blocks: list[list[int]] = [[] for _ in range(num_slots)]
        self.lengths = torch.zeros(num_slots, dtype=torch.long)

    def write(self, layer: int, slots: list[int], new_k: torch.Tensor, new_v: torch.Tensor):
        """Write new keys and values for the given slots at the current lengths."""
        pass

    def read(self, layer: int, total_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the first total_len keys and values of the slots that were just written."""
        raise NotImplementedError

    def advance(self, slots: list[int], num_tokens: int):
        """Advance the lengths of the given slots by the number of tokens."""
        for slot in slots:
            self.lengths[slot] += num_tokens
