"""The retriever protocol shared by sparse, dense and hybrid retrieval."""

from __future__ import annotations

from typing import Protocol

from rag_lab.models import RetrievedChunk


class Retriever(Protocol):
    """Anything that maps a query string to a ranked list of chunks."""

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        """Return at most ``k`` chunks, best first, with ranks starting at 1."""
        ...


def check_k(k: int) -> None:
    """Reject a non-positive cut-off."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
