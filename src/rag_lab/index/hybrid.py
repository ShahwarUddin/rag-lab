"""Hybrid retrieval by reciprocal rank fusion (Cormack et al., 2009)."""

from __future__ import annotations

from collections.abc import Sequence

from rag_lab.index.base import Retriever, check_k
from rag_lab.models import Chunk, RetrievedChunk


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]],
    k: int = 10,
    rrf_k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[RetrievedChunk]:
    """Fuse ranked lists: ``score(c) = sum_i w_i / (rrf_k + rank_i(c))``.

    Chunks are identified by ``chunk.id``. Only ranks matter, so lists with
    incomparable scores (BM25 vs cosine) combine cleanly. Ties break by the
    order in which a chunk was first seen across the input lists.
    """
    check_k(k)
    if rrf_k < 0:
        raise ValueError("rrf_k must be >= 0")
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError(f"{len(rankings)} rankings but {len(weights)} weights")

    fused: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for hit in ranking:
            cid = hit.chunk.id
            chunks.setdefault(cid, hit.chunk)
            fused[cid] = fused.get(cid, 0.0) + weight / (rrf_k + hit.rank)
    first_seen = {cid: i for i, cid in enumerate(chunks)}
    order = sorted(fused, key=lambda cid: (-fused[cid], first_seen[cid]))[:k]
    return [
        RetrievedChunk(chunk=chunks[cid], score=fused[cid], rank=r)
        for r, cid in enumerate(order, start=1)
    ]


class HybridRetriever:
    """Runs several retrievers and fuses their rankings with RRF."""

    def __init__(
        self,
        retrievers: Sequence[Retriever],
        weights: Sequence[float] | None = None,
        rrf_k: int = 60,
        candidates: int = 100,
    ) -> None:
        """Fuse ``retrievers``; each contributes its top ``candidates`` hits."""
        if not retrievers:
            raise ValueError("HybridRetriever needs at least one retriever")
        if weights is not None and len(weights) != len(retrievers):
            raise ValueError(f"{len(retrievers)} retrievers but {len(weights)} weights")
        check_k(candidates)
        self.retrievers = list(retrievers)
        self.weights = list(weights) if weights is not None else None
        self.rrf_k = rrf_k
        self.candidates = candidates

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        """Top ``k`` fused chunks for ``query``."""
        check_k(k)
        depth = max(k, self.candidates)
        rankings = [r.search(query, depth) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, k=k, rrf_k=self.rrf_k, weights=self.weights)
