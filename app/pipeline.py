from functools import partial

from .citations import selected_evidence
from .context import build_context
from .generation import Generator
from .guardrails import coverage, eligible, french
from .hr import CONDITION, EXCEPTION, FINE_PRINT, clauses, conflicting, simplify
from .prompts import render
from .retrieval import Retriever, validate_question
from .schemas import EvidenceSource, Response, Trace


class Pipeline:
    def __init__(self, retriever: Retriever, generator: Generator):
        self.retriever = retriever
        self.generator = generator

    def ask(self, question: str, mode: str = "ask") -> Response:
        if mode not in {"ask", "simplify"}:
            raise ValueError("Unknown operation")
        question = validate_question(question)
        hits = self.retriever.search(question)
        supported, missing = coverage(question, [h for h in hits if eligible(h)])
        context = build_context(supported, partial(render, question), self.generator.tokens,
                                self.generator.input_limit)
        refusal = ("Les documents disponibles ne permettent pas de répondre." if french(question)
                   else "The available policies do not establish an answer.")
        conflicts = conflicting(context.included)
        ids = {h.chunk.chunk_id for h in context.included.values()}
        trace = [Trace(source=h.chunk.source, page=h.chunk.page_number, chunk_id=h.chunk.chunk_id,
                       similarity_score=h.score, included=h.chunk.chunk_id in ids) for h in hits]
        chosen = conflicts
        if context.included and not conflicts:
            chosen = selected_evidence(self.generator.generate(context.prompt), context.included)
        if not chosen:
            return Response(question=question, status="insufficient_evidence", answer=refusal,
                            missing_information=missing or [question], retrieval=trace)
        _, missing = coverage(question, list(chosen.values()))
        answer = "\n".join(f"{h.chunk.text} [{label}]" for label, h in chosen.items())
        if mode == "simplify":
            answer = "\n".join(f"{simplify(h.chunk.text)} [{label}]" for label, h in chosen.items())
        sources = [EvidenceSource(label=label, source=h.chunk.source, page=h.chunk.page_number,
                                  chunk_id=h.chunk.chunk_id, similarity_score=h.score)
                   for label, h in chosen.items()]
        status = "partially_answered" if missing else "answered"
        if conflicts:
            status = "conflicting_evidence"
            message = ("Les clauses citées indiquent des valeurs différentes." if french(question)
                       else "The cited clauses give different values. Confirm which policy applies.")
            answer = message + "\n" + answer
        if not conflicts:
            intro = "Selon les clauses citées" if french(question) else "The cited policies state"
            answer = f"{intro}\n{answer}"
        return Response(question=question, status=status,
                        answer=answer, sources=sources, missing_information=missing,
                        conditions=clauses(chosen, CONDITION), retrieval=trace,
                        exceptions=clauses(chosen, EXCEPTION), fine_print=clauses(chosen, FINE_PRINT))
