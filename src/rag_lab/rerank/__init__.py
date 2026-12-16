"""Rerankers: a cross-encoder from the offline cache and a model-free term-overlap scorer.

The cross-encoder (and torch) is imported only when one is constructed, so
importing this package stays cheap.
"""

from __future__ import annotations

from typing import Any

from rag_lab.rerank.base import Reranker, RerankingRetriever, rerank

CROSS_ENCODERS: tuple[str, ...] = ("bge-reranker-v2-m3",)
OVERLAP = "overlap"


def available_rerankers() -> list[str]:
    """Names accepted by :func:`get_reranker`."""
    return [*CROSS_ENCODERS, OVERLAP]


def get_reranker(name: str, **params: Any) -> Reranker:
    """Build the reranker registered as ``name`` with keyword ``params``."""
    if name == OVERLAP:
        from rag_lab.rerank.overlap import TermOverlapReranker

        return TermOverlapReranker(**params)
    if name in CROSS_ENCODERS:
        from rag_lab.rerank.cross_encoder import CrossEncoderReranker

        return CrossEncoderReranker(model=name, **params)
    raise KeyError(f"unknown reranker {name!r}; available: {available_rerankers()}")


__all__ = ["Reranker", "RerankingRetriever", "available_rerankers", "get_reranker", "rerank"]
