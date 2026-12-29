from .config import Settings
from .vector_store import VectorStore


def validate_question(question: str) -> str:
    if not isinstance(question, str) or not question.strip() or len(question) > 4000:
        raise ValueError("Enter a question containing 1 to 4000 characters")
    return question.strip()


class Retriever:
    def __init__(self, store: VectorStore, encoder, settings: Settings):
        self.store = store
        self.encoder = encoder
        self.settings = settings

    def search(self, question: str, category: str | None = None):
        vector = self.encoder.query(validate_question(question))
        limit = len(self.store.chunks) if category else self.settings.top_k
        rows = self.store.search(vector, limit)
        matches = [(self.store.chunks[row], score) for row, score in rows
                   if score >= self.settings.threshold and
                   (category is None or self.store.chunks[row].policy_category == category)]
        return matches[:self.settings.top_k]
