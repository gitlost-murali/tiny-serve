import torch

from tiny_serve.kv_cache import StaticKVCache


def test_each_slot_keeps_its_own_tokens():
    cache = StaticKVCache(num_layers=1, num_slots=2, max_len=8, num_heads=2, head_dim=4)

    # k and v are: slots, heads, tokens, head_dim
    short_k, short_v = torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4)
    long_k, long_v = torch.randn(1, 2, 5, 4), torch.randn(1, 2, 5, 4)
    new_k, new_v = torch.randn(2, 2, 1, 4), torch.randn(2, 2, 1, 4)

    # A 3-token prompt sits in slot 0 and a 5-token prompt in slot 1
    cache.write(layer=0, slots=[0], new_k=short_k, new_v=short_v)
    cache.advance(slots=[0], num_tokens=3)
    cache.write(layer=0, slots=[1], new_k=long_k, new_v=long_v)
    cache.advance(slots=[1], num_tokens=5)

    # Then both get one new token in the same step
    cache.write(layer=0, slots=[0, 1], new_k=new_k, new_v=new_v)
    cache.advance(slots=[0, 1], num_tokens=1)

    assert cache.lengths.tolist() == [4, 6]
    # cache.k is: layers, slots, heads, max_len, head_dim
    assert torch.equal(cache.k[0, 0, :, :4], torch.cat([short_k[0], new_k[0]], dim=1))
    assert torch.equal(cache.v[0, 0, :, :4], torch.cat([short_v[0], new_v[0]], dim=1))
    assert torch.equal(cache.k[0, 1, :, :6], torch.cat([long_k[0], new_k[1]], dim=1))
    assert torch.equal(cache.v[0, 1, :, :6], torch.cat([long_v[0], new_v[1]], dim=1))
