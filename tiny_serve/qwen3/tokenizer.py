from transformers import AutoTokenizer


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
