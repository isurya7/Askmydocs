"""Request and response models."""
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    status: str
    version: str


class DocumentInfo(BaseModel):
    document_id: str
    filename: str
    chunk_count: int
    uploaded_at: datetime


class DocumentList(BaseModel):
    documents: list[DocumentInfo]
    total: int


class DeleteResponse(BaseModel):
    document_id: str
    deleted_chunks: int


class AskRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(min_length=3, max_length=1000)
    top_k: int | None = Field(None, ge=1, le=20)


class Source(BaseModel):
    document_id: str
    filename: str
    excerpt: str
    score: float


class AskResponse(BaseModel):
    answer: str
    answer_found: bool
    sources: list[Source]