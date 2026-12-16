"""A model-free reranker for tests and offline smoke runs."""

from __future__ import annotations

from collections.abc import Sequence

from rag_lab.index.bm25 import simple_tokenize


class TermOverlapReranker:
    """Scores a passage by the fraction of distinct query terms it contains.

    Not meant to be good: it lets the reranking code path run without a model,
    like the ``hashing`` embedder does for dense retrieval.
    """

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Share of distinct query terms present in each passage (0 for an empty query)."""
        terms = set(simple_tokenize(query))
        if not terms:
            return [0.0] * len(passages)
        return [len(terms.intersection(simple_tokenize(p))) / len(terms) for p in passages]
