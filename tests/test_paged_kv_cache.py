import torch

from tiny_serve.kv_cache import PagedKVCache, StaticKVCache


def test_paged_cache_gives_the_same_k_and_v_with_fewer_blocks():
    static = StaticKVCache(num_layers=2, num_slots=2, max_len=8, num_heads=2, head_dim=4)
    paged = PagedKVCache(
        num_layers=2, num_slots=2, num_blocks=4, block_size=4, num_heads=2, head_dim=4
    )

    # Which slots get how many tokens in each step, and how many blocks are free after it
    steps = [
        ([1], 5, 2),  # a 5-token prompt needs 2 blocks
        ([0], 3, 1),  # a 3-token prompt needs 1 block
        ([0, 1], 1, 1),  # lengths 4 and 6, both still fit in their blocks
        ([0, 1], 1, 0),  # lengths 5 and 7, slot 0 needs a second block
    ]
    for slots, num_tokens, num_free in steps:
        total_len = int(static.lengths[slots].max()) + num_tokens

        for layer in range(2):
            # k and v are: slots, heads, tokens, head_dim
            new_k = torch.randn(len(slots), 2, num_tokens, 4)
            new_v = torch.randn(len(slots), 2, num_tokens, 4)
            static.write(layer, slots, new_k, new_v)
            paged.write(layer, slots, new_k, new_v)

            static_k, static_v = static.read(layer, total_len)
            paged_k, paged_v = paged.read(layer, total_len)
            assert paged_k.shape == static_k.shape
            for row, slot in enumerate(slots):
                # Past its own length a slot holds nothing useful, the mask hides it
                length = int(static.lengths[slot]) + num_tokens
                assert torch.equal(paged_k[row, :, :length], static_k[row, :, :length])
                assert torch.equal(paged_v[row, :, :length], static_v[row, :, :length])

        static.advance(slots, num_tokens)
        paged.advance(slots, num_tokens)
        assert paged.lengths.tolist() == static.lengths.tolist()
        assert len(paged.free_blocks) == num_free


def test_freed_blocks_can_be_used_by_other_slots():
    cache = PagedKVCache(
        num_layers=1, num_slots=2, num_blocks=2, block_size=4, num_heads=2, head_dim=4
    )

    # Slot 0 takes both blocks, then its request finishes
    old_k, old_v = torch.randn(1, 2, 8, 4), torch.randn(1, 2, 8, 4)
    cache.write(layer=0, slots=[0], new_k=old_k, new_v=old_v)
    cache.advance(slots=[0], num_tokens=8)
    assert len(cache.free_blocks) == 0

    cache.free(slot=0)
    assert len(cache.free_blocks) == 2
    assert cache.lengths.tolist() == [0, 0]

    # Now there is one block for a new request in each slot
    k, v = torch.randn(2, 2, 3, 4), torch.randn(2, 2, 3, 4)
    cache.write(layer=0, slots=[0, 1], new_k=k, new_v=v)

    read_k, read_v = cache.read(layer=0, total_len=3)
    assert torch.equal(read_k, k)
    assert torch.equal(read_v, v)
    assert len(cache.free_blocks) == 0


def test_shared_blocks_are_free_when_the_last_slot_is_done():
    cache = PagedKVCache(
        num_layers=1, num_slots=2, num_blocks=3, block_size=4, num_heads=2, head_dim=4
    )

    # An 8-token prompt fills two blocks. Slot 1 starts with the same two, so it takes no new ones.
    prompt_k, prompt_v = torch.randn(1, 2, 8, 4), torch.randn(1, 2, 8, 4)
    cache.write(layer=0, slots=[0], new_k=prompt_k, new_v=prompt_v)
    cache.advance(slots=[0], num_tokens=8)
    cache.fork(from_slot=0, to_slot=1, num_shared_tokens=8)
    assert cache.lengths.tolist() == [8, 8]
    assert len(cache.free_blocks) == 1

    # Slot 0 is done, but slot 1 still needs both blocks
    cache.free(slot=0)
    assert len(cache.free_blocks) == 1

    # Slot 1 goes on with its own token and still sees the prompt
    new_k, new_v = torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4)
    cache.write(layer=0, slots=[1], new_k=new_k, new_v=new_v)
    cache.advance(slots=[1], num_tokens=1)
    k, v = cache.read(layer=0, total_len=9)
    assert torch.equal(k, torch.cat([prompt_k, new_k], dim=2))
    assert torch.equal(v, torch.cat([prompt_v, new_v], dim=2))

    # Now nobody uses them. Every block is free again, and none is in the list twice.
    cache.free(slot=1)
    assert sorted(cache.free_blocks) == [0, 1, 2]


def test_three_slots_share_blocks_twice_in_a_row():
    cache = PagedKVCache(
        num_layers=1, num_slots=3, num_blocks=3, block_size=4, num_heads=2, head_dim=4
    )

    # The second round uses the same blocks again, so nothing may be left over from the first
    for _ in range(2):
        prompt_k, prompt_v = torch.randn(1, 2, 8, 4), torch.randn(1, 2, 8, 4)
        cache.write(layer=0, slots=[0], new_k=prompt_k, new_v=prompt_v)
        cache.advance(slots=[0], num_tokens=8)
        cache.fork(from_slot=0, to_slot=1, num_shared_tokens=8)
        cache.fork(from_slot=0, to_slot=2, num_shared_tokens=8)

        # Slot 2 still needs both blocks after the other two are done
        cache.free(slot=0)
        assert len(cache.free_blocks) == 1
        cache.free(slot=1)
        assert len(cache.free_blocks) == 1

        cache.free(slot=2)
        assert sorted(cache.free_blocks) == [0, 1, 2]


def test_reserved_blocks_can_be_shared():
    cache = PagedKVCache(
        num_layers=1, num_slots=2, num_blocks=3, block_size=4, num_heads=2, head_dim=4
    )

    assert cache.reserve(slot=0, num_tokens=8)
    cache.fork(from_slot=0, to_slot=1, num_shared_tokens=8)

    cache.free(slot=0)
    assert len(cache.free_blocks) == 1
    cache.free(slot=1)
    assert sorted(cache.free_blocks) == [0, 1, 2]


def test_slots_do_not_overwrite_each_other_in_a_half_full_block():
    cache = PagedKVCache(
        num_layers=1, num_slots=2, num_blocks=4, block_size=4, num_heads=2, head_dim=4
    )

    # A 6-token prompt fills one block and half of the next one
    prompt_k, prompt_v = torch.randn(1, 2, 6, 4), torch.randn(1, 2, 6, 4)
    cache.write(layer=0, slots=[0], new_k=prompt_k, new_v=prompt_v)
    cache.advance(slots=[0], num_tokens=6)
    cache.fork(from_slot=0, to_slot=1, num_shared_tokens=6)

    # Both slots write their own 7th token
    new_k, new_v = torch.randn(2, 2, 1, 4), torch.randn(2, 2, 1, 4)
    cache.write(layer=0, slots=[0, 1], new_k=new_k, new_v=new_v)
    cache.advance(slots=[0, 1], num_tokens=1)

    k, v = cache.read(layer=0, total_len=7)
    for slot in range(2):
        assert torch.equal(k[slot], torch.cat([prompt_k[0], new_k[slot]], dim=1))
        assert torch.equal(v[slot], torch.cat([prompt_v[0], new_v[slot]], dim=1))

    # The full block is still shared, only the half full one exists twice
    assert len(cache.free_blocks) == 1
    cache.free(slot=0)
    assert len(cache.free_blocks) == 2
    cache.free(slot=1)
    assert sorted(cache.free_blocks) == [0, 1, 2, 3]


def test_share_only_the_start_of_a_longer_slot():
    cache = PagedKVCache(
        num_layers=2, num_slots=2, num_blocks=5, block_size=4, num_heads=2, head_dim=4
    )

    # Slot 0 has 10 tokens in three blocks. The 6 shared ones end in its second block.
    old_k, old_v = torch.randn(2, 1, 2, 10, 4), torch.randn(2, 1, 2, 10, 4)
    for layer in range(2):
        cache.write(layer, slots=[0], new_k=old_k[layer], new_v=old_v[layer])
    cache.advance(slots=[0], num_tokens=10)
    cache.fork(from_slot=0, to_slot=1, num_shared_tokens=6)

    new_k, new_v = torch.randn(2, 1, 2, 1, 4), torch.randn(2, 1, 2, 1, 4)
    for layer in range(2):
        cache.write(layer, slots=[1], new_k=new_k[layer], new_v=new_v[layer])
        k, v = cache.read(layer, total_len=7)
        assert torch.equal(k, torch.cat([old_k[layer, :, :, :6], new_k[layer]], dim=2))
        assert torch.equal(v, torch.cat([old_v[layer, :, :, :6], new_v[layer]], dim=2))
