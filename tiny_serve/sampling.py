import torch


def sample(
    logits: torch.Tensor, temperature: float, top_k: int | None = None, top_p: float | None = None
) -> torch.Tensor:
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)

    logits = logits / temperature

    if top_k is not None:
        topk = torch.topk(logits, top_k, dim=-1)
        cutoff = topk.values[:, -1:]
        logits = torch.where(
            logits < cutoff, torch.tensor(float("-inf"), device=logits.device), logits
        )
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)
