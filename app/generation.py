from typing import Protocol


class GenerationError(RuntimeError):
    """Provider failed to return a usable completion."""


class Generator(Protocol):
    input_limit: int

    def tokens(self, prompt: str) -> int: ...

    def generate(self, prompt: str) -> str: ...


class LocalGenerator:
    def __init__(self, settings):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(settings.generator_model)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            settings.generator_model, use_safetensors=True).to(settings.device).eval()
        self.input_limit = min(settings.input_limit, self.tokenizer.model_max_length)
        self.output_tokens = settings.output_tokens

    def tokens(self, prompt: str) -> int:
        return len(self.tokenizer.encode(prompt))

    def generate(self, prompt: str) -> str:
        import torch

        batch = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        if batch.input_ids.shape[1] > self.input_limit:
            raise ValueError("Generator input exceeds model budget")
        with torch.inference_mode():
            output = self.model.generate(**batch, max_new_tokens=self.output_tokens,
                                         do_sample=False, num_beams=1)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()
