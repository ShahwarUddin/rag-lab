"""The retrieval dataset type and the loader protocol every dataset source implements."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from rag_lab.models import Document, Query


class RetrievalDataset(BaseModel):
    """A corpus plus judged queries, as used by retrieval benchmarks such as BEIR.

    Each query carries its graded relevance judgements in ``relevant_doc_ids``;
    a grade of 0 means "judged, not relevant", exactly as in BEIR qrels.
    """

    name: str
    split: str
    corpus: list[Document]
    queries: list[Query]
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    @property
    def qrels(self) -> dict[str, dict[str, int]]:
        """Relevance judgements as ``query_id -> {doc_id: grade}``."""
        return {q.id: dict(q.relevant_doc_ids) for q in self.queries}

    def stats(self) -> dict[str, int | float]:
        """Basic size statistics, handy for logs and run reports."""
        n_judgements = sum(len(q.relevant_doc_ids) for q in self.queries)
        n_queries = len(self.queries)
        n_docs = len(self.corpus)
        return {
            "documents": n_docs,
            "queries": n_queries,
            "judgements": n_judgements,
            "judgements_per_query": round(n_judgements / n_queries, 2) if n_queries else 0.0,
            "avg_doc_chars": round(sum(len(d.text) for d in self.corpus) / n_docs, 1)
            if n_docs
            else 0.0,
        }


class DatasetLoader(Protocol):
    """Anything that can produce a :class:`RetrievalDataset` for a split."""

    def load(
        self, split: str = "test", limit: int | None = None, corpus_limit: int | None = None
    ) -> RetrievalDataset:
        """Load ``split``, keeping at most ``limit`` queries and ``corpus_limit`` documents."""
        ...
