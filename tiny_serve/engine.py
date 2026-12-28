import uuid
from collections import deque
from dataclasses import dataclass, field

import torch

from tiny_serve.kv_cache import SeatKVCache
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own


@dataclass
class Request:
    id: uuid.UUID
    prompt: list[int]
    max_new_tokens: int
    generated_tokens: list[int] = field(default_factory=list)


class InferenceEngine:
    def __init__(
        self,
        model: Qwen3ForCausalLM_own,
        num_seats: int,
        max_len: int,
        end_token_id: int | None = None,
    ):
        self.max_len = max_len
        self.kv_cache = SeatKVCache(
            num_layers=len(model.layers),
            num_seats=num_seats,
            max_len=max_len,
            num_heads=8,
            head_dim=128,
            device=model.device,
        )
        # bit of smell to hardcode this here. tinymodel in tests should have a config.
        # actuallly, model should have a config
        self.waiting: deque[Request] = deque()
        self.running: dict[int, Request] = {}
        self.answers: dict[uuid.UUID, list[int]] = {}
        self.model = model
        self.end_token_id = end_token_id

    def add_request(self, prompt: list[int], max_new_tokens: int) -> uuid.UUID:
        request_id = uuid.uuid4()
        if len(prompt) + max_new_tokens > self.max_len:
            raise ValueError(f"Prompt and expected max new tokens will exceed the {self.max_len}")
        self.waiting.append(
            Request(
                id=request_id,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
            )
        )
        return request_id

    @torch.no_grad()
    def step(self) -> None:
        """Fill the free seats, then give every running request one new token."""
        for seat in range(self.kv_cache.num_seats):
            if seat not in self.running and self.waiting:
                request = self.waiting.popleft()
                self.running[seat] = request

                input_ids = torch.tensor([request.prompt]).to(self.model.device)
                logits, _ = self.model(
                    input_ids=input_ids,
                    kv_cache=self.kv_cache,
                    seats=[seat],
                )
                self._add_token(seat=seat, token=int(logits[0, -1].argmax()))

        # we prefilled, lets start decoding now
        seats = list(self.running)
        if not seats:
            return
        # get all last tokens, one row per seat
        last_tokens = [[self.running[seat].generated_tokens[-1]] for seat in seats]
        input_ids = torch.tensor(last_tokens, device=self.model.device)
        logits, _ = self.model(input_ids=input_ids, kv_cache=self.kv_cache, seats=seats)
        for row, seat in enumerate(seats):
            self._add_token(seat=seat, token=int(logits[row, -1].argmax()))

    def run(self) -> dict[uuid.UUID, list[int]]:
        """Run until every request is finished."""
        while self.waiting or self.running:
            self.step()
        return self.answers

    def _add_token(self, seat: int, token: int) -> None:
        request = self.running[seat]
        request.generated_tokens.append(token)
        reached_max = len(request.generated_tokens) == request.max_new_tokens
        if reached_max or token == self.end_token_id:
            self.answers[request.id] = request.generated_tokens
            del self.running[seat]
            self.kv_cache.lengths[seat] = 0
