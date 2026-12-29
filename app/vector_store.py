from pathlib import Path

import faiss
import numpy as np

from .records import Chunk


class StoreError(ValueError):
    """Index contents or configuration are incompatible."""


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        vectors = np.array(vectors, dtype=np.float32, order="C", copy=True)
        if not chunks or vectors.ndim != 2 or len(vectors) != len(chunks):
            raise StoreError("Expected one vector for each nonempty chunk collection")
        if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise StoreError("Invalid embedding values")
        self.chunks = tuple(chunks)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        faiss.normalize_L2(vectors)
        self.index.add(vectors)

    def search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        query = np.array(vector, dtype=np.float32, order="C", copy=True)
        if query.shape != (1, self.index.d) or k < 1:
            raise StoreError("Invalid query shape or top-k")
        faiss.normalize_L2(query)
        scores, ids = self.index.search(query, min(k, self.index.ntotal))
        return [(int(row), float(score)) for row, score in zip(ids[0], scores[0])]
