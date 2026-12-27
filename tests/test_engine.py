import torch

from tests.tiny_model import tiny_random_model
from tiny_serve.engine import InferenceEngine


def test_prompt_joins_as_soon_as_a_seat_is_free():
    torch.manual_seed(0)
    model = tiny_random_model().to("cuda")
    prompt_a, prompt_b, prompt_c = (torch.randint(0, 1000, (n,)).tolist() for n in (4, 6, 3))

    # Three prompts but only two seats, so C has to wait
    engine = InferenceEngine(model, num_seats=2, max_len=16)
    a = engine.add_request(prompt_a, max_new_tokens=2)
    b = engine.add_request(prompt_b, max_new_tokens=8)
    c = engine.add_request(prompt_c, max_new_tokens=3)
    answers = engine.run()

    # Each prompt gets the same tokens as when it runs alone
    for request, prompt, num_tokens in ((a, prompt_a, 2), (b, prompt_b, 8), (c, prompt_c, 3)):
        alone = model.generate(torch.tensor([prompt]).to(model.device), max_new_tokens=num_tokens)
        assert answers[request] == alone[0, len(prompt) :].tolist()

    # Answers are in the order they finished. C beats B only if it did not wait for B.
    assert list(answers) == [a, c, b]
