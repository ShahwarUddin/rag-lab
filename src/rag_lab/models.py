"""Core data types shared by every stage of a pipeline."""

from __future__ import annotations

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A source document before chunking."""

    id: str
    text: str
    title: str | None = None
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A retrievable unit produced from a document."""

    id: str
    doc_id: str
    text: str
    position: int = Field(ge=0, description="0-based index of the chunk within its document")
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class Query(BaseModel):
    """A question posed to the pipeline, optionally with known relevant documents."""

    id: str
    text: str
    relevant_doc_ids: dict[str, int] = Field(
        default_factory=dict, description="doc_id -> graded relevance, as in BEIR qrels"
    )


class RetrievedChunk(BaseModel):
    """A chunk returned by a retriever with its score and rank."""

    chunk: Chunk
    score: float
    rank: int = Field(ge=1)
