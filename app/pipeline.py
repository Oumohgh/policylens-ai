from functools import partial

from .citations import selected_evidence
from .context import build_context
from .generation import Generator
from .guardrails import coverage, eligible, french
from .prompts import render
from .retrieval import Retriever, validate_question


class Pipeline:
    def __init__(self, retriever: Retriever, generator: Generator):
        self.retriever = retriever
        self.generator = generator

    def ask(self, question: str):
        question = validate_question(question)
        hits = self.retriever.search(question)
        supported, missing = coverage(question, [h for h in hits if eligible(h)])
        context = build_context(supported, partial(render, question), self.generator.tokens,
                                self.generator.input_limit)
        refusal = ("Les documents disponibles ne permettent pas de répondre." if french(question)
                   else "The available policies do not establish an answer.")
        chosen = {}
        if context.included:
            chosen = selected_evidence(self.generator.generate(context.prompt), context.included)
        if not chosen:
            return {"question": question, "status": "insufficient_evidence", "answer": refusal,
                    "missing_information": missing or [question]}
        _, missing = coverage(question, list(chosen.values()))
        answer = "\n".join(f"{h.chunk.text} [{label}]" for label, h in chosen.items())
        return {"question": question, "status": "partially_answered" if missing else "answered",
                "answer": answer, "missing_information": missing}
