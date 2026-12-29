from collections.abc import Callable
from dataclasses import dataclass

from .retrieval import Hit


@dataclass(frozen=True)
class Context:
    prompt: str
    included: dict[str, Hit]


def build_context(hits: list[Hit], render: Callable[[dict[str, Hit]], str],
                  tokens: Callable[[str], int], limit: int) -> Context:
    if tokens(render({})) > limit:
        raise ValueError("Instructions and question exceed generator input limit")
    first, rest = [], []
    documents = set()
    for hit in hits:
        (rest if hit.chunk.document_id in documents else first).append(hit)
        documents.add(hit.chunk.document_id)
    included = {}
    for hit in first + rest:
        label = f"E{len(included) + 1}"
        candidate = {**included, label: hit}
        if tokens(render(candidate)) <= limit:
            included = candidate
    return Context(render(included), included)
