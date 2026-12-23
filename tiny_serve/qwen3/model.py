import torch
from transformers import AutoTokenizer


class Qwen3ForCausalLM_own(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(151936, 1024)
        self.layers = None
        self.lm_head = torch.nn.Linear(1024, 151936)

    def forward(self, input_ids, attention_mask=None):
        hidden_states = self.embed_tokens(input_ids)
        # XXX: loop over layers soon
        logits = self.lm_head(hidden_states)
        return logits


class Qwen3Tokenizer:
    def __init__(self, model_name_or_path: str = "Qwen/Qwen3-0.6B"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    def tokenize(self, prompt: str):
        messages = [{"role": "user", "content": prompt}]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        return self.tokenizer([text], return_tensors="pt")

    def decode(self, output_ids, skip_special_tokens=True):
        return self.tokenizer.decode(output_ids, skip_special_tokens=skip_special_tokens)


if __name__ == "__main__":
    model = Qwen3ForCausalLM_own()
    with torch.no_grad():
        qwen3_tokenizer = Qwen3Tokenizer()
        input_ids = qwen3_tokenizer.tokenize("Hello, how are you?")
        outputs = model(input_ids["input_ids"], attention_mask=input_ids["attention_mask"])

        print(outputs)
        print(qwen3_tokenizer.decode(outputs[0].argmax(dim=-1).squeeze().tolist()))
