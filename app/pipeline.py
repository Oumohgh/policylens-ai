from functools import partial

from .context import build_context
from .generation import Generator
from .prompts import render
from .retrieval import Retriever, validate_question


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
