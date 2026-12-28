import uuid
from collections import deque
from dataclasses import dataclass, field

import torch

from tiny_serve.kv_cache import StaticKVCache
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.sampling import GREEDY, SamplingParams, sample


@dataclass
class Request:
    id: uuid.UUID
    prompt: list[int]
    max_new_tokens: int
    sampling_params: SamplingParams
    generated_tokens: list[int] = field(default_factory=list)


class InferenceEngine:
    def __init__(
        self,
        model: Qwen3ForCausalLM_own,
        num_slots: int,
        max_len: int,
        end_token_id: int | None = None,
        chunk_size: int = 64,
    ):
        self.max_len = max_len
        self.chunk_size = chunk_size  # not used yet
        self.kv_cache = StaticKVCache(
            num_layers=len(model.layers),
            num_slots=num_slots,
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

    def add_request(
        self,
        prompt: list[int],
        max_new_tokens: int,
        sampling_params: SamplingParams = GREEDY,
    ) -> uuid.UUID:
        request_id = uuid.uuid4()
        if len(prompt) + max_new_tokens > self.max_len:
            raise ValueError(f"Prompt and expected max new tokens will exceed the {self.max_len}")
        self.waiting.append(
            Request(
                id=request_id,
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                sampling_params=sampling_params,
            )
        )
        return request_id

    @torch.no_grad()
    def step(self) -> None:
        """Fill the free slots, then give every running request one new token."""
        for slot in range(self.kv_cache.num_slots):
            if slot not in self.running and self.waiting:
                request = self.waiting.popleft()
                self.running[slot] = request

                input_ids = torch.tensor([request.prompt]).to(self.model.device)
                logits, _ = self.model(
                    input_ids=input_ids,
                    kv_cache=self.kv_cache,
                    slots=[slot],
                )
                next_token = sample(logits[:, -1], request.sampling_params)
                self._add_token(slot=slot, token=int(next_token))

        # we prefilled, lets start decoding now
        slots = list(self.running)
        if not slots:
            return
        # get all last tokens, one row per slot
        last_tokens = [[self.running[slot].generated_tokens[-1]] for slot in slots]
        input_ids = torch.tensor(last_tokens, device=self.model.device)
        logits, _ = self.model(input_ids=input_ids, kv_cache=self.kv_cache, slots=slots)
        for row, slot in enumerate(slots):
            next_token = sample(logits[row : row + 1, -1], self.running[slot].sampling_params)
            self._add_token(slot=slot, token=int(next_token))

    def run(self) -> dict[uuid.UUID, list[int]]:
        """Run until every request is finished."""
        while self.waiting or self.running:
            self.step()
        return self.answers

    def _add_token(self, slot: int, token: int) -> None:
        request = self.running[slot]
        request.generated_tokens.append(token)
        reached_max = len(request.generated_tokens) == request.max_new_tokens
        if reached_max or token == self.end_token_id:
            self.answers[request.id] = request.generated_tokens
            del self.running[slot]
            self.kv_cache.lengths[slot] = 0
