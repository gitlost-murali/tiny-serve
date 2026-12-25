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

    if top_p is not None:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        total_before = cumulative_probs - sorted_probs
        sorted_probs = torch.where(total_before < top_p, sorted_probs, 0)

        # Put the probs back in token id order
        probs = torch.zeros_like(probs).scatter(-1, sorted_indices, sorted_probs)

    return torch.multinomial(probs, num_samples=1)
