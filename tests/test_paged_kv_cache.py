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
