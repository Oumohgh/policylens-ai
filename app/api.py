from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .config import Settings
from .generation import GenerationError
from .pipeline import Pipeline
from .schemas import Response, Trace


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    question: str = Field(min_length=1, max_length=4000)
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

    @api.exception_handler(RequestValidationError)
    @api.exception_handler(ValueError)
    async def invalid_request(request: Request, exc: Exception):
        return JSONResponse(status_code=422, content={"detail": "Invalid question or token budget"})

    @api.exception_handler(GenerationError)
    async def provider_failure(request: Request, exc: Exception):
        return JSONResponse(status_code=503, content={"detail": "Generation provider unavailable"})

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
