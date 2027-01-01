import torch

from tests.tiny_model import tiny_cache, tiny_random_model
from tiny_serve.engine import InferenceEngine
from tiny_serve.kv_cache import PagedKVCache
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.sampling import SamplingParams


@torch.no_grad()
def generate_without_cache(
    model: Qwen3ForCausalLM_own, prompt: list[int], num_tokens: int
) -> list[int]:
    """The slow way: send the full text again for every new token."""
    tokens = list(prompt)
    for _ in range(num_tokens):
        cache = tiny_cache(max_len=len(tokens), device=model.device)
        logits, _ = model(torch.tensor([tokens], device=model.device), cache, slots=[0])
        tokens.append(int(logits[0, -1].argmax()))
    return tokens[len(prompt) :]


def test_prompt_joins_as_soon_as_a_slot_is_free():
    torch.manual_seed(0)
    model = tiny_random_model().to("cuda")
    prompt_a, prompt_b, prompt_c = (torch.randint(0, 1000, (n,)).tolist() for n in (4, 6, 3))

    # Three prompts but only two slots, so C has to wait
    engine = InferenceEngine(model, tiny_cache(num_slots=2, max_len=16, device="cuda"))
    a = engine.add_request(prompt_a, max_new_tokens=2)
    b = engine.add_request(prompt_b, max_new_tokens=8)
    c = engine.add_request(prompt_c, max_new_tokens=3)
    answers = engine.run()

    # Each prompt gets the same tokens as when it runs alone and without a cache
    for request, prompt, num_tokens in ((a, prompt_a, 2), (b, prompt_b, 8), (c, prompt_c, 3)):
        assert answers[request] == generate_without_cache(model, prompt, num_tokens)

    # Answers are in the order they finished. C beats B only if it did not wait for B.
    assert list(answers) == [a, c, b]


def test_request_stops_at_end_token():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompt = torch.randint(0, 1000, (4,)).tolist()

    # Nothing stops this one, so it writes all 8 tokens
    engine = InferenceEngine(model, tiny_cache(num_slots=1, max_len=16))
    request = engine.add_request(prompt, max_new_tokens=8)
    all_tokens = engine.run()[request]
    assert len(all_tokens) == 8

    # Say the 2nd new token is the end token. It should be the last one in the answer.
    engine = InferenceEngine(model, tiny_cache(num_slots=1, max_len=16), end_token_id=all_tokens[1])
    request = engine.add_request(prompt, max_new_tokens=8)
    assert engine.run()[request] == all_tokens[:2]


def test_each_request_uses_its_own_sampling_settings():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompt = torch.randint(0, 1000, (4,)).tolist()

    # Same prompt in the same batch, only the sampling settings differ
    engine = InferenceEngine(model, tiny_cache(num_slots=4, max_len=16))
    greedy = engine.add_request(prompt, max_new_tokens=8)
    sampled = engine.add_request(
        prompt, max_new_tokens=8, sampling_params=SamplingParams(temperature=1.0)
    )
    only_top_1 = engine.add_request(
        prompt, max_new_tokens=8, sampling_params=SamplingParams(temperature=1.0, top_k=1)
    )
    tiny_top_p = engine.add_request(
        prompt, max_new_tokens=8, sampling_params=SamplingParams(temperature=1.0, top_p=1e-9)
    )
    answers = engine.run()

    assert answers[sampled] != answers[greedy]
    # These two can only pick the most likely token, so they must match greedy
    assert answers[only_top_1] == answers[greedy]
    assert answers[tiny_top_p] == answers[greedy]


def test_long_prompt_does_not_stop_the_running_request():
    torch.manual_seed(0)
    model = tiny_random_model()
    short_prompt, long_prompt = (torch.randint(0, 1000, (n,)).tolist() for n in (3, 10))

    engine = InferenceEngine(model, tiny_cache(num_slots=2, max_len=16), chunk_size=4)
    short = engine.add_request(short_prompt, max_new_tokens=8)
    engine.step()  # prefill gives the 1st token, decode the 2nd
    long = engine.add_request(long_prompt, max_new_tokens=3)

    # The long prompt needs three steps: 4 + 4 + 2 tokens.
    # The short request gets a token in each of them. The long one gets none before its last chunk.
    num_tokens = []
    for _ in range(3):
        engine.step()
        num_tokens.append([len(engine.running[slot].generated_tokens) for slot in (0, 1)])
    assert num_tokens == [[3, 0], [4, 0], [5, 2]]

    # Cutting the prompt into chunks does not change the answers
    answers = engine.run()
    assert answers[short] == generate_without_cache(model, short_prompt, 8)
    assert answers[long] == generate_without_cache(model, long_prompt, 3)


def test_only_one_chunk_per_step():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompt_a, prompt_b = (torch.randint(0, 1000, (8,)).tolist() for _ in range(2))

    engine = InferenceEngine(model, tiny_cache(num_slots=2, max_len=16), chunk_size=4)
    engine.add_request(prompt_a, max_new_tokens=8)
    engine.add_request(prompt_b, max_new_tokens=8)

    # Both prompts need two chunks. A goes first, and B starts when A's prompt is done.
    num_tokens = []
    for _ in range(4):
        engine.step()
        num_tokens.append([len(engine.running[slot].generated_tokens) for slot in (0, 1)])
    assert num_tokens == [[0, 0], [2, 0], [3, 0], [4, 2]]


def test_paged_cache_gives_the_same_answers_as_static_cache():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompts = [torch.randint(0, 1000, (n,)).tolist() for n in (3, 10, 6)]

    static = tiny_cache(num_slots=2, max_len=16)
    # The three requests need 2 + 4 + 3 blocks, so the last one has to reuse some
    paged = PagedKVCache(
        num_layers=2, num_slots=2, num_blocks=7, block_size=4, num_heads=8, head_dim=128
    )

    answers = []
    for cache in (static, paged):
        engine = InferenceEngine(model, cache, chunk_size=4)
        requests = [engine.add_request(prompt, max_new_tokens=6) for prompt in prompts]
        results = engine.run()
        answers.append([results[request] for request in requests])

    assert answers[0] == answers[1]
    assert len(paged.free_blocks) == 7


def test_request_waits_until_there_are_enough_blocks_for_its_prompt():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompt_a, prompt_b, prompt_c = (torch.randint(0, 1000, (n,)).tolist() for n in (10, 8, 3))

    # The prompts need 3, 2 and 1 blocks. There is a slot for everyone, but only 4 blocks.
    cache = PagedKVCache(
        num_layers=2, num_slots=3, num_blocks=4, block_size=4, num_heads=8, head_dim=128
    )
    engine = InferenceEngine(model, cache, chunk_size=4)
    a = engine.add_request(prompt_a, max_new_tokens=2)
    b = engine.add_request(prompt_b, max_new_tokens=2)
    c = engine.add_request(prompt_c, max_new_tokens=2)

    # A has written only its first chunk, but the blocks for its whole prompt are taken.
    # C would fit into the last block, but B was here first.
    engine.step()
    assert [request.id for request in engine.running.values()] == [a]
    assert [request.id for request in engine.waiting] == [b, c]

    answers = engine.run()
    for request, prompt in ((a, prompt_a), (b, prompt_b), (c, prompt_c)):
        assert answers[request] == generate_without_cache(model, prompt, 2)
    assert len(cache.free_blocks) == 4


def test_newest_request_is_paused_when_the_blocks_run_out():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompt_a, prompt_b, prompt_c = (torch.randint(0, 1000, (n,)).tolist() for n in (7, 8, 3))

    # With chunks of 8, B is paused after its first token. With 4, in the middle of its prompt.
    for chunk_size in (8, 4):
        # The prompts of A and B take 2 blocks each, so A finds no free block for its 9th token
        cache = PagedKVCache(
            num_layers=2, num_slots=2, num_blocks=4, block_size=4, num_heads=8, head_dim=128
        )
        engine = InferenceEngine(model, cache, chunk_size=chunk_size)
        a = engine.add_request(prompt_a, max_new_tokens=6)
        b = engine.add_request(prompt_b, max_new_tokens=6)
        c = engine.add_request(prompt_c, max_new_tokens=8)

        engine.step()
        while len(engine.running) == 2:
            engine.step()

        # B is newer than A, so B is paused. It is still ahead of C.
        assert [request.id for request in engine.running.values()] == [a]
        assert [request.id for request in engine.waiting] == [b, c]

        # Pausing does not change the answers
        answers = engine.run()
        assert answers[a] == generate_without_cache(model, prompt_a, 6)
        assert answers[b] == generate_without_cache(model, prompt_b, 6)
        assert answers[c] == generate_without_cache(model, prompt_c, 8)
        assert len(cache.free_blocks) == 4


def test_request_can_be_paused_twice():
    torch.manual_seed(1)
    model = tiny_random_model()
    prompt_a, prompt_b, prompt_c = (torch.randint(0, 1000, (n,)).tolist() for n in (4, 3, 3))

    # C is the newest, so it makes room for the others. It starts again when B is done, but A keeps
    # growing and C has to make room once more.
    cache = PagedKVCache(
        num_layers=2, num_slots=3, num_blocks=4, block_size=4, num_heads=8, head_dim=128
    )
    engine = InferenceEngine(model, cache)
    a = engine.add_request(prompt_a, max_new_tokens=8)
    b = engine.add_request(prompt_b, max_new_tokens=3)
    c = engine.add_request(prompt_c, max_new_tokens=6)
    answers = engine.run()

    assert answers[a] == generate_without_cache(model, prompt_a, 8)
    assert answers[b] == generate_without_cache(model, prompt_b, 3)
    assert answers[c] == generate_without_cache(model, prompt_c, 6)
    assert len(cache.free_blocks) == 4


def test_samples_of_the_same_prompt_share_its_blocks():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompt, other_prompt = (torch.randint(0, 1000, (n,)).tolist() for n in (10, 6))

    cache = PagedKVCache(
        num_layers=2, num_slots=3, num_blocks=12, block_size=4, num_heads=8, head_dim=128
    )
    engine = InferenceEngine(model, cache, chunk_size=4)
    sample_lengths = (5, 8, 9, 6)
    samples = [engine.add_request(prompt, max_new_tokens=n) for n in sample_lengths]
    other = engine.add_request(other_prompt, max_new_tokens=4)

    # The first sample needs 3 steps for the prompt. The others wait for it.
    for _ in range(3):
        engine.step()
        assert [request.id for request in engine.running.values()] == samples[:1]

    # Now two more start. All three share the 2 full blocks and have 1 block of their own.
    engine.step()
    assert [request.id for request in engine.running.values()] == samples[:3]
    assert len(cache.free_blocks) == 12 - (2 + 3)

    # The 4th sample starts when the first is done, from a sample that is already longer
    answers = engine.run()
    for sample, num_tokens in zip(samples, sample_lengths, strict=True):
        assert answers[sample] == generate_without_cache(model, prompt, num_tokens)
    assert answers[other] == generate_without_cache(model, other_prompt, 4)
    assert len(cache.free_blocks) == 12
