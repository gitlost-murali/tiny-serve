import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from tiny_serve.engine import InferenceEngine
from tiny_serve.engine_thread import EngineThread
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer
from tiny_serve.sampling import SamplingParams

logger = logging.getLogger(__name__)


class GenerateRequest(BaseModel):
    prompt: str
    num_samples: int = Field(default=1, ge=1, le=64)
    max_new_tokens: int = Field(default=256, ge=1)
    temperature: float = Field(default=0, ge=0)
    top_k: int | None = Field(default=None, ge=1)
    top_p: float | None = Field(default=None, gt=0, le=1)


class Sample(BaseModel):
    text: str
    num_tokens: int


class GenerateResponse(BaseModel):
    num_prompt_tokens: int
    samples: list[Sample]


class Health(BaseModel):
    num_running: int
    num_waiting: int


def create_app(engine: InferenceEngine, tokenizer: Qwen3Tokenizer) -> FastAPI:
    engine_thread = EngineThread(engine)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine_thread.start()
        yield
        engine_thread.stop()

    app = FastAPI(title="tiny-serve", lifespan=lifespan)

    @app.get("/health")
    def health() -> Health:
        if not engine_thread.is_alive:
            raise HTTPException(status_code=503, detail="The engine is not running")
        return Health(num_running=len(engine.running), num_waiting=len(engine.waiting))

    @app.post("/generate")
    async def generate(request: GenerateRequest) -> GenerateResponse:
        start = time.perf_counter()
        prompt = tokenizer.tokenize(request.prompt)["input_ids"][0].tolist()
        params = SamplingParams(request.temperature, request.top_k, request.top_p)
        try:
            futures = [
                engine_thread.submit(prompt, request.max_new_tokens, params)
                for _ in range(request.num_samples)
            ]
        except RuntimeError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
        try:
            answers = await asyncio.gather(*(asyncio.wrap_future(future) for future in futures))
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

        num_tokens = sum(len(answer) for answer in answers)
        seconds = time.perf_counter() - start
        logger.info(
            f"{len(prompt)} prompt tokens, {len(answers)} samples, {num_tokens} new tokens, "
            f"{seconds:.2f} s, {num_tokens / seconds:.0f} tokens/s"
        )
        return GenerateResponse(
            num_prompt_tokens=len(prompt),
            samples=[
                Sample(text=tokenizer.decode(answer), num_tokens=len(answer)) for answer in answers
            ],
        )

    return app
