import pytest
from fastapi.testclient import TestClient

from tiny_serve.cli import build_parser, load_engine
from tiny_serve.qwen3.tokenizer import Qwen3Tokenizer
from tiny_serve.server import create_app


@pytest.mark.integration
def test_generate_over_http():
    args = build_parser().parse_args(["serve", "--cache-tokens", "1024", "--num-slots", "2"])
    tokenizer = Qwen3Tokenizer()
    engine = load_engine(args, tokenizer)

    prompt = tokenizer.tokenize("Say hi")["input_ids"][0].tolist()
    request_id = engine.add_request(prompt, max_new_tokens=10)
    expected = tokenizer.decode(engine.run().pop(request_id))

    with TestClient(create_app(engine, tokenizer)) as client:
        assert client.get("/health").json() == {"num_running": 0, "num_waiting": 0}

        body = {"prompt": "Say hi", "num_samples": 3, "max_new_tokens": 10}
        response = client.post("/generate", json=body)
        assert response.status_code == 200
        assert response.json() == {
            "num_prompt_tokens": len(prompt),
            "samples": [{"text": expected, "num_tokens": 10}] * 3,
        }

        too_long = client.post("/generate", json={"prompt": "Say hi", "max_new_tokens": 5000})
        assert too_long.status_code == 400
        negative = client.post("/generate", json={"prompt": "Say hi", "temperature": -1})
        assert negative.status_code == 422
