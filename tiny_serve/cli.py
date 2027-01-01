import argparse
import logging

import torch
import uvicorn

from tiny_serve.engine import InferenceEngine
from tiny_serve.kv_cache import PagedKVCache
from tiny_serve.qwen3.model import Qwen3ForCausalLM_own
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer
from tiny_serve.sampling import SamplingParams
from tiny_serve.server import create_app


def load_engine(args: argparse.Namespace, tokenizer: Qwen3Tokenizer) -> InferenceEngine:
    model = Qwen3ForCausalLM_own.from_hf().to(args.device)
    kv_cache = PagedKVCache(
        num_layers=len(model.layers),
        num_slots=args.num_slots,
        num_blocks=args.cache_tokens // args.block_size,
        block_size=args.block_size,
        num_heads=8,
        head_dim=128,
        device=args.device,
    )
    end_token_id = tokenizer.tokenizer.eos_token_id
    return InferenceEngine(model, kv_cache, end_token_id=end_token_id, chunk_size=args.chunk_size)


def generate(args: argparse.Namespace) -> None:
    tokenizer = Qwen3Tokenizer()
    engine = load_engine(args, tokenizer)
    prompt = tokenizer.tokenize(args.prompt)["input_ids"][0].tolist()
    params = SamplingParams(args.temperature, args.top_k, args.top_p)
    request_ids = [
        engine.add_request(prompt, args.max_new_tokens, params) for _ in range(args.num_samples)
    ]
    answers = engine.run()
    for number, request_id in enumerate(request_ids, start=1):
        if len(request_ids) > 1:
            print(f"--- sample {number}")
        print(tokenizer.decode(answers[request_id]))


def serve(args: argparse.Namespace) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    tokenizer = Qwen3Tokenizer()
    uvicorn.run(create_app(load_engine(args, tokenizer), tokenizer), host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    engine_options = argparse.ArgumentParser(add_help=False)
    engine_options.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    engine_options.add_argument("--num-slots", type=int, default=16, help="requests at once")
    engine_options.add_argument("--cache-tokens", type=int, default=8192, help="for all slots")
    engine_options.add_argument("--block-size", type=int, default=16, help="tokens per block")
    engine_options.add_argument("--chunk-size", type=int, default=64, help="prefill per step")

    parser = argparse.ArgumentParser(prog="tiny-serve")
    commands = parser.add_subparsers(required=True)

    generate_parser = commands.add_parser(
        "generate", parents=[engine_options], help="answer one prompt and exit"
    )
    generate_parser.add_argument("prompt")
    generate_parser.add_argument("--num-samples", type=int, default=1)
    generate_parser.add_argument("--max-new-tokens", type=int, default=256)
    generate_parser.add_argument("--temperature", type=float, default=0)
    generate_parser.add_argument("--top-k", type=int)
    generate_parser.add_argument("--top-p", type=float)
    generate_parser.set_defaults(run=generate)

    serve_parser = commands.add_parser(
        "serve", parents=[engine_options], help="answer prompts over HTTP"
    )
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.set_defaults(run=serve)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.run(args)
