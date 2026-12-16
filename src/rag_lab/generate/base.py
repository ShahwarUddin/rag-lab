"""The generator protocol and the answer record every generator returns."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from rag_lab.models import Chunk


class Answer(BaseModel):
    """A generated answer with its citations and the cost of producing it."""

    question: str
    text: str = Field(description="The answer with reasoning blocks removed")
    context_ids: list[str] = Field(description="Chunk ids shown to the model, in prompt order")
    cited_ids: list[str] = Field(
        default_factory=list, description="Chunk ids cited in the answer, first citation first"
    )
    invalid_citations: list[int] = Field(
        default_factory=list, description="Citation numbers that point to no passage"
    )
    abstained: bool = Field(default=False, description="The model said the context is not enough")
    provider: str
    model: str
    prompt_version: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = Field(ge=0.0, description="Duration of the successful request only")
    retries: int = Field(default=0, ge=0, description="Failed attempts before it")
    retry_wait_s: float = Field(default=0.0, ge=0.0, description="Back-off slept between attempts")
    finish_reason: str | None = None


class Generator(Protocol):
    """Anything that answers a question from a list of context chunks."""

    @property
    def name(self) -> str:
        """Stable identifier of provider and model, used in reports and cache keys."""
        ...

    def generate(self, question: str, contexts: Sequence[Chunk]) -> Answer:
        """Answer ``question`` from ``contexts``; passage ``i`` is cited as ``[i]`` (1-based)."""
        ...
