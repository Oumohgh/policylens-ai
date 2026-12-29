from functools import partial

from .context import build_context
from .generation import Generator
from .retrieval import Hit, Retriever, validate_question


def render(question: str, evidence: dict[str, Hit]) -> str:
    passages = "\n".join(f"{label}: {hit.chunk.text}" for label, hit in evidence.items())
    return f"Select evidence labels that answer the question.\n{passages}\nQuestion: {question}"


class Pipeline:
    def __init__(self, retriever: Retriever, generator: Generator):
        self.retriever = retriever
        self.generator = generator

    def ask(self, question: str):
        question = validate_question(question)
        hits = self.retriever.search(question)
        context = build_context(hits, partial(render, question), self.generator.tokens,
                                self.generator.input_limit)
        return self.generator.generate(context.prompt) if context.included else ""
