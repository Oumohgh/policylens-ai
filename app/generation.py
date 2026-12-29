from typing import Protocol


class GenerationError(RuntimeError):
    """Provider failed to return a usable completion."""


class Generator(Protocol):
    input_limit: int

    def tokens(self, prompt: str) -> int: ...

    def generate(self, prompt: str) -> str: ...
