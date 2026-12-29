from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from .config import Settings
from .pipeline import Pipeline
from .schemas import Response, Trace


class Question(BaseModel):
    question: str
    mode: Literal["ask", "simplify"] = "ask"


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app):
        if pipeline is None:
            from .service import open_pipeline
            app.state.pipeline = open_pipeline(Settings.from_env())
        else:
            app.state.pipeline = pipeline
        yield
        del app.state.pipeline

    api = FastAPI(title="PolicyLens AI", lifespan=lifespan)

    @api.get("/health")
    def health():
        return {"status": "ready"}

    @api.post("/api/v1/ask", response_model=Response)
    def ask(body: Question):
        return api.state.pipeline.ask(body.question, body.mode)

    @api.post("/api/v1/retrieve", response_model=list[Trace])
    def retrieve(body: Question):
        hits = api.state.pipeline.retriever.search(body.question)
        return [Trace(source=h.chunk.source, page=h.chunk.page_number, chunk_id=h.chunk.chunk_id,
                      similarity_score=h.score, included=False) for h in hits]
    return api


app = create_app()
