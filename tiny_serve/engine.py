import uuid
from collections import deque
from dataclasses import dataclass, field

import torch

from tiny_serve.kv_cache import KVCache
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.sampling import GREEDY, SamplingParams, sample


@dataclass
class Request:
    id: uuid.UUID
    prompt: list[int]
    to_prefill: list[int]
    max_new_tokens: int
    sampling_params: SamplingParams
    generated_tokens: list[int] = field(default_factory=list)
    num_prefilled: int = 0

    @property
    def is_prefilled(self) -> bool:
        return self.num_prefilled == len(self.to_prefill)

    def next_tokens(self, chunk_size: int) -> list[int]:
        """The tokens the model should see next. Only looks, changes nothing."""
        if self.is_prefilled:
            return self.generated_tokens[-1:]
        return self.to_prefill[self.num_prefilled : self.num_prefilled + chunk_size]


class InferenceEngine:
    def __init__(
        self,
        model: Qwen3ForCausalLM_own,
        kv_cache: KVCache,
        end_token_id: int | None = None,
        chunk_size: int = 64,
    ):
        self.kv_cache = kv_cache
        self.chunk_size = chunk_size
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
        if len(prompt) + max_new_tokens > self.kv_cache.max_len:
            raise ValueError(
                f"Prompt and expected max new tokens will exceed the {self.kv_cache.max_len}"
            )
        self.waiting.append(
            Request(
                id=request_id,
                prompt=prompt,
                to_prefill=prompt,
                max_new_tokens=max_new_tokens,
                sampling_params=sampling_params,
            )
        )
        return request_id

    @torch.no_grad()
    def step(self) -> None:
        """Fill the free slots, prefill one chunk, then decode one token per ready request."""
        for slot in range(self.kv_cache.num_slots):
            if slot not in self.running and self.waiting:
                if not self.kv_cache.reserve(slot, len(self.waiting[0].to_prefill)):
                    break
                self.running[slot] = self.waiting.popleft()

        # One chunk per step, for the request that has been running the longest
        prefilling = [slot for slot, request in self.running.items() if not request.is_prefilled]
        if prefilling:
            slot = prefilling[0]
            request = self.running[slot]
            chunk = request.next_tokens(self.chunk_size)
            input_ids = torch.tensor([chunk], device=self.model.device)
            logits, _ = self.model(input_ids=input_ids, kv_cache=self.kv_cache, slots=[slot])
            request.num_prefilled += len(chunk)
            if request.is_prefilled:
                next_token = sample(logits[:, -1], request.sampling_params)
                self._add_token(slot=slot, token=int(next_token))

        # Decode, but skip requests that are still in the middle of their prompt
        slots = self._prefilled_slots()
        while not self.kv_cache.can_grow(slots):
            self._pause_newest()
            slots = self._prefilled_slots()
        if not slots:
            return
        # get all last tokens, one row per slot
        last_tokens = [self.running[slot].next_tokens(self.chunk_size) for slot in slots]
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

    def _prefilled_slots(self) -> list[int]:
        return [slot for slot, request in self.running.items() if request.is_prefilled]

    def _pause_newest(self) -> None:
        """Take the newest request out of its slot, so the others get its blocks."""
        slot, request = self.running.popitem()
        self.kv_cache.free(slot)
        # The tokens it already generated are kept, but their k and v are gone
        request.to_prefill = request.prompt + request.generated_tokens
        request.num_prefilled = 0
        self.waiting.appendleft(request)

    def _add_token(self, slot: int, token: int) -> None:
        request = self.running[slot]
        request.generated_tokens.append(token)
        reached_max = len(request.generated_tokens) == request.max_new_tokens
        if reached_max or token == self.end_token_id:
            self.answers[request.id] = request.generated_tokens
            del self.running[slot]
            self.kv_cache.free(slot)
