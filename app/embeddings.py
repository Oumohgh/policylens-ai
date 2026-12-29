import numpy as np
from sentence_transformers import SentenceTransformer

from .config import Settings


class Embeddings:
    def __init__(self, settings: Settings):
        self.name = settings.embedding_model
        self.model = SentenceTransformer(self.name, device=settings.device,
                                         model_kwargs={"use_safetensors": True})
        family = self.name.lower()
        self.passage_prefix = "passage: " if "e5" in family else ""
        self.query_prefix = "query: " if "e5" in family else ""
        self.max_length = self.model.max_seq_length
        self.dimension = self.model.get_sentence_embedding_dimension()
        self.batch_size = settings.batch_size

    def passage_tokens(self, text: str) -> int:
        return len(self.model.tokenizer.encode(self.passage_prefix + text,
                                               add_special_tokens=True))

    def passages(self, texts: list[str]) -> np.ndarray:
        return self.model.encode([self.passage_prefix + text for text in texts],
                                 batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False)

    def query(self, question: str) -> np.ndarray:
        value = self.query_prefix + question
        if len(self.model.tokenizer.encode(value)) > self.max_length:
            raise ValueError("Question exceeds embedding token limit")
        return self.model.encode([value], normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=False)
