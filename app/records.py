from pydantic import BaseModel, ConfigDict, Field


class Source(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    document_id: str
    source: str
    filename: str
    file_type: str
    page_number: int | None = Field(None, ge=1)
    section_title: str | None = None
    policy_category: str | None = None


class Section(Source):
    text: str


class Chunk(Section):
    chunk_id: str
    position: int = Field(ge=0)
