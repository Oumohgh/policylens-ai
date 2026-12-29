from hashlib import sha256
import json
from zipfile import BadZipFile

from .chunking import make_chunks
from .config import Settings
from .ingestion import load_documents
from .vector_store import VectorStore


def prepare_index(settings: Settings, encoder, rebuild: bool = False):
    sections, issues = load_documents(settings.documents)
    limit = min(settings.chunk_size, encoder.max_length)
    chunks = make_chunks(sections, encoder.passage_tokens, limit, settings.overlap)
    identity = [encoder.name, encoder.dimension, [c.chunk_id for c in chunks]]
    signature = sha256(json.dumps(identity).encode()).hexdigest()
    path = settings.storage / "index.npz"
    if path.is_file() and not rebuild:
        try:
            store = VectorStore.load(path, signature)
            if list(store.chunks) == chunks and store.index.d == encoder.dimension:
                return store, issues
        except (ValueError, OSError, EOFError, KeyError, BadZipFile):
            pass
    store = VectorStore(chunks, encoder.passages([c.text for c in chunks]))
    if store.index.d != encoder.dimension:
        raise ValueError("Passage embedding dimension differs from encoder")
    store.save(path, signature)
    return store, issues
