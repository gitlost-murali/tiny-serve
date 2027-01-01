import math

import torch
from torch.nn.utils.rnn import pad_sequence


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

    def reserve(self, slot: int, num_tokens: int) -> bool:
        """Always True, the memory of every slot is already reserved."""
        return True

    def can_grow(self, slots: list[int]) -> bool:
        """Always True, the memory of every slot is already reserved."""
        return True

    def fork(self, from_slot: int, to_slot: int, num_shared_tokens: int) -> None:
        """Start to_slot with a copy of the first num_shared_tokens of from_slot."""
        for cache in (self.k, self.v):
            cache[:, to_slot, :, :num_shared_tokens] = cache[:, from_slot, :, :num_shared_tokens]
        self.lengths[to_slot] = num_shared_tokens

    def free(self, slot: int) -> None:
        """Make the slot empty, so another request can use it."""
        self.lengths[slot] = 0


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
        self.max_len = num_blocks * block_size  # if one slot gets all the blocks
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.k = torch.zeros(num_layers, num_blocks, num_heads, block_size, head_dim, device=device)
        self.v = torch.zeros(num_layers, num_blocks, num_heads, block_size, head_dim, device=device)

        self.free_blocks = list(range(num_blocks))
        self.slot_blocks: list[list[int]] = [[] for _ in range(num_slots)]
        self.lengths = torch.zeros(num_slots, dtype=torch.long)
        self.num_users = [0] * num_blocks  # how many slots use each block

    def write(self, layer: int, slots: list[int], new_k: torch.Tensor, new_v: torch.Tensor):
        """Write new keys and values for the given slots at the current lengths."""
        if layer == 0:
            self._set_write_positions(slots, num_tokens=new_k.shape[2])

        self.k[layer][self.block_ids, :, self.offsets] = new_k.transpose(1, 2)
        self.v[layer][self.block_ids, :, self.offsets] = new_v.transpose(1, 2)

    def read(self, layer: int, total_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the first total_len keys and values of the slots that were just written."""
        k = self.k[layer][self.padded_blocks]  # slots, blocks, heads, block_size, head_dim
        v = self.v[layer][self.padded_blocks]
        k = k.transpose(1, 2).flatten(2, 3)  # slots, heads, tokens, head_dim
        v = v.transpose(1, 2).flatten(2, 3)
        return k[:, :, :total_len], v[:, :, :total_len]

    def _set_write_positions(self, slots: list[int], num_tokens: int) -> None:
        self._take_blocks(slots, num_tokens)

        # Slots can own different numbers of blocks, so shorter lists are filled up with 0
        owned = [torch.tensor(self.slot_blocks[slot]) for slot in slots]
        padded_blocks = pad_sequence(owned, batch_first=True)

        token_positions = self.lengths[slots].unsqueeze(1) + torch.arange(num_tokens)
        block_ids = padded_blocks.gather(1, token_positions // self.block_size)
        offsets = token_positions % self.block_size

        self.padded_blocks = padded_blocks.to(self.k.device)
        self.block_ids = block_ids.to(self.k.device)
        self.offsets = offsets.to(self.k.device)

    def _take_blocks(self, slots: list[int], num_tokens: int) -> None:
        for slot in slots:
            num_needed = math.ceil((int(self.lengths[slot]) + num_tokens) / self.block_size)
            while len(self.slot_blocks[slot]) < num_needed:
                if not self.free_blocks:
                    raise ValueError(f"No free blocks left for slot {slot}")
                self.slot_blocks[slot].append(self._take_block())

    def _take_block(self) -> int:
        block = self.free_blocks.pop()
        self.num_users[block] = 1
        return block

    def advance(self, slots: list[int], num_tokens: int):
        """Advance the lengths of the given slots by the number of tokens."""
        for slot in slots:
            self.lengths[slot] += num_tokens

    def reserve(self, slot: int, num_tokens: int) -> bool:
        """Take the blocks for a prompt. Return False if there aren't enough."""
        num_blocks_needed = math.ceil(num_tokens / self.block_size)
        if num_blocks_needed > len(self.free_blocks):
            return False
        self.slot_blocks[slot] = [self._take_block() for _ in range(num_blocks_needed)]
        return True

    def can_grow(self, slots: list[int]) -> bool:
        """Are there enough free blocks for one more token in each of these slots?"""
        num_full = 0
        for slot in slots:
            if len(self.slot_blocks[slot]) * self.block_size == int(self.lengths[slot]):
                num_full += 1
        return num_full <= len(self.free_blocks)

    def fork(self, from_slot: int, to_slot: int, num_shared_tokens: int) -> None:
        """Start to_slot with the first num_shared_tokens of from_slot, using the same blocks."""
        num_shared_blocks = math.floor(num_shared_tokens / self.block_size)
        shared_blocks = self.slot_blocks[from_slot][:num_shared_blocks]
        for block in shared_blocks:
            self.num_users[block] += 1
        self.slot_blocks[to_slot] = shared_blocks

        fractional_block_tokens = num_shared_tokens % self.block_size
        if fractional_block_tokens:
            self.slot_blocks[to_slot].append(self._take_block())
            from_block = self.slot_blocks[from_slot][num_shared_blocks]
            to_block = self.slot_blocks[to_slot][-1]
            for cache in (self.k, self.v):
                cache[:, to_block, :, :fractional_block_tokens] = cache[
                    :, from_block, :, :fractional_block_tokens
                ]

        self.lengths[to_slot] = num_shared_tokens

    def free(self, slot: int) -> None:
        """Make the slot empty and give back the blocks that no other slot uses."""
        for block in self.slot_blocks[slot]:
            self.num_users[block] -= 1
            if self.num_users[block] == 0:
                self.free_blocks.append(block)
        self.slot_blocks[slot] = []
        self.lengths[slot] = 0


KVCache = StaticKVCache | PagedKVCache
