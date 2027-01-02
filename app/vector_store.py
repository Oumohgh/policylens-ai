import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path

import faiss
import numpy as np

from .records import Chunk


class StoreError(ValueError):
    """Index contents or configuration are incompatible."""


def _unit_vectors(vectors: np.ndarray) -> np.ndarray:
    # Accumulate in float64 to avoid float32 overflow/underflow in the norm.
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1, keepdims=True)
    if not np.isfinite(vectors).all() or np.any(norms == 0):
        raise StoreError("Invalid embedding values")
    return np.ascontiguousarray(vectors / norms, dtype=np.float32)


class VectorStore:
    def __init__(self, chunks: list[Chunk], vectors: np.ndarray):
        vectors = np.array(vectors, dtype=np.float32, order="C", copy=True)
        if not chunks or vectors.ndim != 2 or len(vectors) != len(chunks):
            raise StoreError("Expected one vector for each nonempty chunk collection")
        if vectors.shape[1] == 0 or len({c.chunk_id for c in chunks}) != len(chunks):
            raise StoreError("Invalid dimension or duplicate chunk identifiers")
        self.chunks = tuple(chunks)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(_unit_vectors(vectors))

    def search(self, vector: np.ndarray, k: int) -> list[tuple[int, float]]:
        query = np.array(vector, dtype=np.float32, order="C", copy=True)
        if query.shape != (1, self.index.d) or k < 1:
            raise StoreError("Invalid query shape or top-k")
        query = _unit_vectors(query)
        scores, ids = self.index.search(query, min(k, self.index.ntotal))
        return [(int(row), float(score)) for row, score in zip(ids[0], scores[0])]

    def save(self, path: Path, signature: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = json.dumps({"signature": signature, "version": 1,
                               "chunks": [c.model_dump() for c in self.chunks]})
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
        try:
            with temp.open("wb") as stream:
                np.savez(stream, vectors=self.index.reconstruct_n(0, self.index.ntotal),
                         metadata=np.frombuffer(metadata.encode(), dtype=np.uint8))
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, signature: str) -> "VectorStore":
        archive = np.load(path, allow_pickle=False)
        if isinstance(archive, np.ndarray):
            raise StoreError("Invalid index archive")
        with archive:
            metadata = json.loads(archive["metadata"].tobytes())
            if not isinstance(metadata, dict) or not isinstance(metadata.get("chunks"), list):
                raise StoreError("Invalid index metadata")
            if metadata.get("version") != 1 or signature != metadata.get("signature"):
                raise StoreError("Stale index")
            chunks = [Chunk.model_validate(item) for item in metadata["chunks"]]
            return cls(chunks, archive["vectors"])
