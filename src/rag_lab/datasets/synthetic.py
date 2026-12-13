"""A tiny hand-written dataset for unit tests and smoke runs of downstream stages."""

from __future__ import annotations

from rag_lab.datasets.base import RetrievalDataset
from rag_lab.datasets.beir import build_dataset
from rag_lab.models import Document

_DOCS: list[tuple[str, str | None, str]] = [
    ("d1", "Index funds", "An index fund tracks a market index and has low fees."),
    ("d2", "Bond basics", "A bond pays fixed coupons until maturity, then returns the principal."),
    (
        "d3",
        "Inflation",
        "Inflation erodes purchasing power; central banks raise rates to fight it.",
    ),
    ("d4", None, "Photosynthesis converts light, water and carbon dioxide into glucose."),
    ("d5", "Vaccines", "Vaccines train the immune system using weakened or inactive antigens."),
    ("d6", None, "Mitochondria produce most of the ATP a cell uses for energy."),
]

_QUERIES: dict[str, str] = {
    "q1": "Why do index funds have low fees?",
    "q2": "What happens to a bond at maturity?",
    "q3": "How do central banks respond to inflation?",
    "q4": "How do plants make glucose?",
    "q5": "Which organelle produces ATP?",
    "q6": "Unjudged question that every loader must drop",
}

_QRELS: dict[str, dict[str, int]] = {
    "q1": {"d1": 2},
    "q2": {"d2": 2, "d1": 0},
    "q3": {"d3": 2, "d1": 1},
    "q4": {"d4": 1},
    "q5": {"d6": 2, "d5": 0},
}


class SyntheticLoader:
    """Loader for the built-in six-document dataset; every split has the same content."""

    name = "synthetic"

    def load(
        self, split: str = "test", limit: int | None = None, corpus_limit: int | None = None
    ) -> RetrievalDataset:
        """Return the synthetic dataset, applying the same limits as BEIR datasets."""
        corpus = [Document(id=i, title=t, text=x) for i, t, x in _DOCS]
        return build_dataset(
            name=self.name,
            split=split,
            corpus=corpus,
            query_texts=dict(_QUERIES),
            qrels={q: dict(r) for q, r in _QRELS.items()},
            limit=limit,
            corpus_limit=corpus_limit,
        )
