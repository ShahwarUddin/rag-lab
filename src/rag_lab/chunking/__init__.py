"""Chunkers that turn documents into retrievable chunks.

Configs name chunkers by string; :func:`get_chunker` maps a name and its
parameters to an instance.
"""

from __future__ import annotations

from rag_lab.chunking.base import Chunker, chunk_documents
from rag_lab.chunking.fixed import FixedSizeChunker
from rag_lab.chunking.recursive import RecursiveChunker
from rag_lab.chunking.semantic import SemanticChunker

CHUNKERS: dict[str, type[FixedSizeChunker] | type[RecursiveChunker] | type[SemanticChunker]] = {
    "fixed": FixedSizeChunker,
    "recursive": RecursiveChunker,
    "semantic": SemanticChunker,
}


def get_chunker(name: str, **params: int | str) -> Chunker:
    """Instantiate the chunker registered as ``name`` with keyword ``params``."""
    try:
        cls = CHUNKERS[name]
    except KeyError:
        raise KeyError(f"unknown chunker {name!r}; available: {sorted(CHUNKERS)}") from None
    return cls(**params)  # type: ignore[arg-type]


__all__ = [
    "CHUNKERS",
    "Chunker",
    "FixedSizeChunker",
    "RecursiveChunker",
    "SemanticChunker",
    "chunk_documents",
    "get_chunker",
]
