from dataclasses import dataclass

from .lexical import BM25
from .records import Chunk
from .config import Settings
from .vector_store import VectorStore


def validate_question(question: str) -> str:
    if not isinstance(question, str) or not question.strip() or len(question) > 4000:
        raise ValueError("Enter a question containing 1 to 4000 characters")
    return question.strip()


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    neighbor: bool = False


class Retriever:
    def __init__(self, store: VectorStore, encoder, settings: Settings):
        self.store = store
        self.encoder = encoder
        self.settings = settings
        self.lexical = BM25([c.text for c in store.chunks]) if settings.hybrid else None

    def search(self, question: str, category: str | None = None):
        vector = self.encoder.query(validate_question(question))
        limit = len(self.store.chunks) if category or self.lexical or self.settings.neighbors else self.settings.top_k
        rows = self.store.search(vector, limit)
        if self.lexical:
            lexical = self.lexical.rank(question)
            dense = {row: rank for rank, (row, _) in enumerate(rows, 1)}
            def fused(item):
                row = item[0]
                return 1 / (60 + dense[row]) + (1 / (60 + lexical[row]) if row in lexical else 0)
            rows.sort(key=fused, reverse=True)
        matches = [(self.store.chunks[row], score) for row, score in rows
                   if score >= self.settings.threshold and
                   (category is None or self.store.chunks[row].policy_category == category)]
        seen = set()
        hits = []
        for chunk, score in matches:
            key = (chunk.document_id, chunk.page_number, chunk.section_title, chunk.text)
            if key not in seen:
                hits.append(Hit(chunk, score))
                seen.add(key)
        seeds = hits[:self.settings.top_k]
        if self.settings.neighbors:
            cosine_scores = dict(rows)
            positions = {(h.chunk.document_id, h.chunk.position + offset)
                         for h in seeds for offset in (-1, 1)}
            selected = {h.chunk.chunk_id for h in seeds}
            for row, chunk in enumerate(self.store.chunks):
                if (chunk.document_id, chunk.position) in positions and chunk.chunk_id not in selected:
                    if category is not None and chunk.policy_category != category:
                        continue
                    score = cosine_scores[row]
                    if score >= self.settings.threshold:
                        seeds.append(Hit(chunk, score, neighbor=True))
        return seeds
