"""Configuration is read when a service starts, never at import time."""
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    documents: Path = Path("documents")
    storage: Path = Path("storage")
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    generator_model: str = "google/flan-t5-base"
    provider: Literal["local", "groq"] = "local"
    device: str = "cpu"
    chunk_size: int = Field(96, gt=0)
    overlap: int = Field(16, ge=0)
    batch_size: int = Field(32, gt=0)
    top_k: int = Field(6, ge=1, le=100)
    threshold: float = Field(0.35, ge=-1, le=1)
    hybrid: bool = False
    neighbors: bool = False
    input_limit: int = Field(512, gt=0)
    output_tokens: int = Field(192, gt=0)
    groq_model: str = ""
    groq_tokenizer: str = ""
    timeout: float = Field(30, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_overlap(self):
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self

    @classmethod
    def from_env(cls) -> "Settings":
        return cls.model_validate({
            name: os.environ[key] for name in cls.model_fields
            if (key := "POLICYLENS_" + name.upper()) in os.environ
        })
