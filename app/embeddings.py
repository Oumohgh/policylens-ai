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
