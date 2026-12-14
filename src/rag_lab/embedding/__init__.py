"""Embedders: local sentence-transformers models, OpenAI, and a disk cache around either.

Heavy dependencies (torch, the OpenAI client) are imported only when an
embedder is constructed, so importing this package stays cheap.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rag_lab.embedding.base import Embedder, l2_normalize
from rag_lab.embedding.cache import CachedEmbedder

LOCAL_MODELS: tuple[str, ...] = ("bge-m3", "e5-large-v2")
OPENAI_MODELS: tuple[str, ...] = ("text-embedding-3-small", "text-embedding-3-large")
HASHING = "hashing"


def available_embedders() -> list[str]:
    """Names accepted by :func:`get_embedder`."""
    return [*LOCAL_MODELS, *OPENAI_MODELS, HASHING]


def get_embedder(name: str, cache_dir: Path | None = None, **params: Any) -> Embedder:
    """Build the embedder registered as ``name``, optionally wrapped in a disk cache."""
    embedder: Embedder
    if name == HASHING:
        from rag_lab.embedding.hashing import HashingEmbedder

        embedder = HashingEmbedder(**params)
    elif name in LOCAL_MODELS:
        from rag_lab.embedding.sentence_transformer import SentenceTransformerEmbedder

        embedder = SentenceTransformerEmbedder(model=name, **params)
    elif name in OPENAI_MODELS:
        from rag_lab.embedding.openai import OpenAIEmbedder

        embedder = OpenAIEmbedder(model=name, **params)
    else:
        raise KeyError(f"unknown embedder {name!r}; available: {available_embedders()}")
    return CachedEmbedder(embedder, cache_dir) if cache_dir is not None else embedder


__all__ = [
    "CachedEmbedder",
    "Embedder",
    "available_embedders",
    "get_embedder",
    "l2_normalize",
]
