import torch

from tiny_serve.sampling import SamplingParams, sample


def test_temperature_zero_picks_the_most_likely_token():
    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0], [3.0, 1.0, 4.0, 2.0]])

    next_token = sample(logits, SamplingParams(temperature=0))

    assert next_token.tolist() == [[1], [2]]


def test_temperature_changes_how_often_each_token_is_picked():
    torch.manual_seed(0)
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0]]).repeat(20_000, 1)
    # the row is repeated 20k times -> (20_000, 4)
    for temperature, expected in [
        (0.5, [0.865, 0.117, 0.016, 0.002]),
        (1.0, [0.644, 0.237, 0.087, 0.032]),
        (2.0, [0.455, 0.276, 0.167, 0.102]),
    ]:
        next_token = sample(logits, SamplingParams(temperature=temperature))

        assert next_token.shape == (20_000, 1)
        how_often = torch.bincount(next_token.flatten(), minlength=4) / 20_000
        torch.testing.assert_close(how_often, torch.tensor(expected), atol=0.02, rtol=0)


def test_top_k_only_picks_from_the_k_best_tokens():
    torch.manual_seed(0)
    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0]]).repeat(20_000, 1)

    next_token = sample(logits, SamplingParams(temperature=1.0, top_k=2))

    how_often = torch.bincount(next_token.flatten(), minlength=4) / 20_000
    # Only the scores 4 and 3 are left, and their chances add up to 1 again
    assert how_often[0] == 0 and how_often[2] == 0
    torch.testing.assert_close(how_often, torch.tensor([0, 0.731, 0, 0.269]), atol=0.02, rtol=0)


def test_top_p_keeps_the_best_tokens_until_they_reach_p():
    torch.manual_seed(0)
    logits = torch.tensor([[1.0, 4.0, 2.0, 3.0]]).repeat(20_000, 1)

    for top_p, expected in [
        (0.5, [0, 1, 0, 0]),  # 0.644 is already enough
        (0.8, [0, 0.731, 0, 0.269]),  # 0.644 is not enough, 0.644 + 0.237 is
        (0.9, [0, 0.665, 0.090, 0.245]),  # needs a third token
    ]:
        next_token = sample(logits, SamplingParams(temperature=1.0, top_p=top_p))

        how_often = torch.bincount(next_token.flatten(), minlength=4) / 20_000
        assert ((how_often > 0) == (torch.tensor(expected) > 0)).all()
        torch.testing.assert_close(how_often, torch.tensor(expected).float(), atol=0.02, rtol=0)
