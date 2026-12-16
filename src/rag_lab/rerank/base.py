"""The reranker protocol and a retriever that reranks another retriever's candidates."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from rag_lab.index.base import Retriever, check_k
from rag_lab.models import RetrievedChunk


class Reranker(Protocol):
    """Scores (query, passage) pairs; a higher score means more relevant."""

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """One relevance score per passage, in input order."""
        ...


def rerank(
    reranker: Reranker, query: str, candidates: Sequence[RetrievedChunk], k: int | None = None
) -> list[RetrievedChunk]:
    """Re-order ``candidates`` by ``reranker`` scores and keep the top ``k`` (all when None).

    Returned items carry the reranker score and new ranks starting at 1. Ties keep
    the order of the first-stage ranking, so a constant scorer changes nothing.
    """
    if k is not None:
        check_k(k)
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda c: c.rank)
    scores = reranker.score(query, [c.chunk.text for c in ordered])
    if len(scores) != len(ordered):
        raise ValueError(f"reranker returned {len(scores)} scores for {len(ordered)} passages")
    by_score = sorted(range(len(ordered)), key=lambda i: -scores[i])
    top = by_score if k is None else by_score[:k]
    return [
        RetrievedChunk(chunk=ordered[i].chunk, score=float(scores[i]), rank=rank)
        for rank, i in enumerate(top, start=1)
    ]


class RerankingRetriever:
    """Reranks the first ``candidates`` results of another retriever.

    ``search(query, k)`` fetches ``max(k, candidates)`` results, reranks the first
    ``candidates`` and, when ``k`` is larger, appends the rest in first-stage
    order. Recall at cut-offs beyond ``candidates`` therefore matches the first
    stage. Appended items keep their first-stage scores, which are not comparable
    with reranker scores; use the ranks.
    """

    def __init__(self, retriever: Retriever, reranker: Reranker, candidates: int = 100) -> None:
        """Rerank the first ``candidates`` results of ``retriever`` with ``reranker``."""
        check_k(candidates)
        self.retriever = retriever
        self.reranker = reranker
        self.candidates = candidates

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        """The reranked head followed by the first-stage tail, cut at ``k``."""
        check_k(k)
        first_stage = sorted(
            self.retriever.search(query, max(k, self.candidates)), key=lambda c: c.rank
        )
        head = rerank(self.reranker, query, first_stage[: self.candidates])
        tail = [
            item.model_copy(update={"rank": len(head) + i})
            for i, item in enumerate(first_stage[self.candidates :], start=1)
        ]
        return (head + tail)[:k]
