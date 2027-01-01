import pytest
import torch

from tests.tiny_model import tiny_cache, tiny_random_model
from tiny_serve.engine import InferenceEngine
from tiny_serve.engine_thread import EngineThread


def test_requests_can_arrive_while_the_engine_is_busy():
    torch.manual_seed(0)
    model = tiny_random_model()
    prompts = [torch.randint(0, 1000, (n,)).tolist() for n in (4, 6, 3)]

    engine = InferenceEngine(model, tiny_cache(num_slots=2, max_len=32))
    request_ids = [engine.add_request(prompt, max_new_tokens=20) for prompt in prompts]
    expected = engine.run()

    engine_thread = EngineThread(InferenceEngine(model, tiny_cache(num_slots=2, max_len=32)))
    engine_thread.start()
    answers = [engine_thread.submit(prompt, max_new_tokens=20) for prompt in prompts]
    for request_id, answer in zip(request_ids, answers, strict=True):
        assert answer.result(timeout=30) == expected[request_id]

    # Idle for a moment, and then it goes on
    again = engine_thread.submit(prompts[0], max_new_tokens=20)
    assert again.result(timeout=30) == expected[request_ids[0]]

    engine_thread.stop()
    with pytest.raises(RuntimeError):
        engine_thread.submit(prompts[0], max_new_tokens=20)


def test_a_request_that_is_too_long_does_not_stop_the_others():
    torch.manual_seed(0)
    engine_thread = EngineThread(InferenceEngine(tiny_random_model(), tiny_cache(max_len=8)))
    engine_thread.start()
    too_long = engine_thread.submit([1, 2, 3], max_new_tokens=100)
    fits = engine_thread.submit([1, 2, 3], max_new_tokens=4)

    with pytest.raises(ValueError):
        too_long.result(timeout=30)
    assert len(fits.result(timeout=30)) == 4
    engine_thread.stop()


def test_stopping_gives_unfinished_requests_an_error():
    torch.manual_seed(0)
    engine_thread = EngineThread(InferenceEngine(tiny_random_model(), tiny_cache(max_len=4096)))
    engine_thread.start()
    answer = engine_thread.submit([1, 2, 3], max_new_tokens=4000)
    engine_thread.stop()
    with pytest.raises(RuntimeError):
        answer.result(timeout=30)
