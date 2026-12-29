import logging

from .config import Settings
from .embeddings import Embeddings
from .generation import LocalGenerator
from .groq import GroqGenerator
from .indexing import prepare_index
from .pipeline import Pipeline
from .retrieval import Retriever


def open_pipeline(settings: Settings) -> Pipeline:
    encoder = Embeddings(settings)
    store, issues = prepare_index(settings, encoder)
    if issues:
        logging.getLogger(__name__).warning("%d ingestion warnings; use the index command for details", len(issues))
    generator = GroqGenerator(settings) if settings.provider == "groq" else LocalGenerator(settings)
    return Pipeline(Retriever(store, encoder, settings), generator)
