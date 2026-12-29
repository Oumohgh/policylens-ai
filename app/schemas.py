from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator


class EvidenceSource(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    source: str
    page: int | None = Field(default=None, ge=1)
    chunk_id: str
    similarity_score: float = Field(allow_inf_nan=False)


class Trace(BaseModel):
    source: str
    page: int | None
    chunk_id: str
    similarity_score: float
    included: bool


class Response(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    retrieval: list[Trace] = Field(default_factory=list)
    status: Literal["answered", "partially_answered", "insufficient_evidence", "conflicting_evidence"]
    answer: str = Field(min_length=1)
    conditions: list[str] = Field(default_factory=list)
    exceptions: list[str] = Field(default_factory=list)
    fine_print: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    sources: list[EvidenceSource] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_evidence(self):
        if self.status != "insufficient_evidence" and not self.sources:
            raise ValueError("A policy answer requires sources")
        if self.status == "partially_answered" and not self.missing_information:
            raise ValueError("A partial answer must identify the missing evidence")
        return self
