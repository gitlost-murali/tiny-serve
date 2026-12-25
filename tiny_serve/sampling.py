import torch


def sample(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature

    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
