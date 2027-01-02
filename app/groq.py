import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

from .config import Settings
from .generation import GenerationError


class GroqGenerator:
    def __init__(self, settings: Settings):
        from transformers import AutoTokenizer

        self.key = os.environ.get("GROQ_API_KEY")
        if not all((self.key, settings.groq_model, settings.groq_tokenizer)):
            raise ValueError("Configure a Groq key, model and matching chat tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(settings.groq_tokenizer)
        self.settings = settings
        self.input_limit = min(settings.input_limit, self.tokenizer.model_max_length) - settings.output_tokens
        if self.input_limit < 1:
            raise ValueError("Context window must accommodate the reserved output")

    def tokens(self, prompt: str) -> int:
        return len(self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True))

    def generate(self, prompt: str) -> str:
        if self.tokens(prompt) > self.input_limit:
            raise ValueError("Groq input exceeds budget")
        payload = {"model": self.settings.groq_model, "temperature": 0,
                   "max_completion_tokens": self.settings.output_tokens,
                   "messages": [{"role": "user", "content": prompt}]}
        request = Request("https://api.groq.com/openai/v1/chat/completions",
                          data=json.dumps(payload).encode(),
                          headers={"Authorization": f"Bearer {self.key}",
                                   "Content-Type": "application/json"})
        try:
            with urlopen(request, timeout=self.settings.timeout) as response:
                choice = json.load(response)["choices"][0]
                if choice.get("finish_reason") != "stop":
                    raise ValueError("Incomplete completion")
                content = choice["message"]["content"]
                if not isinstance(content, str) or not content.strip():
                    raise ValueError("Invalid completion")
                return content
        except (OSError, URLError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise GenerationError("External provider unavailable or invalid response") from None
