"""Retrieval metrics (recall@k, MRR@k, nDCG@k) computed against BEIR-style qrels.

Metrics work on document ids. A retriever returns chunks, and several chunks may
come from the same document, so :func:`ranked_doc_ids` collapses a chunk ranking
into a document ranking by keeping the first (best-ranked) occurrence of each doc.

A document counts as relevant when its graded relevance in the qrels is > 0.
nDCG uses linear gains (gain = relevance grade), as pytrec_eval does for BEIR.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence

from rag_lab.models import RetrievedChunk

Qrels = Mapping[str, int]
"""doc_id -> graded relevance for a single query."""


def ranked_doc_ids(retrieved: Iterable[RetrievedChunk]) -> list[str]:
    """Collapse retrieved chunks into a deduplicated document ranking, ordered by rank."""
    seen: set[str] = set()
    ranking: list[str] = []
    for item in sorted(retrieved, key=lambda r: r.rank):
        doc_id = item.chunk.doc_id
        if doc_id not in seen:
            seen.add(doc_id)
            ranking.append(doc_id)
    return ranking


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")


def _relevant(qrels: Qrels) -> set[str]:
    return {doc_id for doc_id, grade in qrels.items() if grade > 0}


def recall_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    """Fraction of relevant documents that appear in the top ``k`` of ``ranking``.

    Returns 0.0 when the query has no relevant documents.
    """
    _check_k(k)
    relevant = _relevant(qrels)
    if not relevant:
        return 0.0
    hits = len(relevant.intersection(ranking[:k]))
    return hits / len(relevant)


def mrr_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    """Reciprocal rank of the first relevant document within the top ``k``, else 0.0."""
    _check_k(k)
    relevant = _relevant(qrels)
    for position, doc_id in enumerate(ranking[:k], start=1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranking: Sequence[str], qrels: Qrels, k: int) -> float:
    """Normalised discounted cumulative gain at ``k`` with graded (linear) gains.

    Returns 0.0 when the query has no relevant documents.
    """
    _check_k(k)
    dcg = sum(
        max(qrels.get(doc_id, 0), 0) / math.log2(position + 1)
        for position, doc_id in enumerate(ranking[:k], start=1)
    )
    ideal_grades = sorted((g for g in qrels.values() if g > 0), reverse=True)[:k]
    idcg = sum(grade / math.log2(position + 1) for position, grade in enumerate(ideal_grades, 1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(
    run: Mapping[str, Sequence[str]],
    qrels: Mapping[str, Qrels],
    ks: Sequence[int] = (1, 5, 10),
) -> dict[str, float]:
    """Average recall@k, MRR@k and nDCG@k over all queries that have a relevant document.

    ``run`` maps query id to a ranked list of document ids; ``qrels`` maps query id
    to that query's graded judgements. Queries in ``qrels`` that are missing from
    ``run`` score 0 (stricter than pytrec_eval, which silently drops them). Queries
    without any relevant document are skipped. Keys look like ``"ndcg@10"``.
    """
    for k in ks:
        _check_k(k)
    judged = [qid for qid, q in qrels.items() if _relevant(q)]
    metrics: dict[str, float] = {}
    if not judged:
        return {f"{name}@{k}": 0.0 for k in ks for name in ("recall", "mrr", "ndcg")}
    for k in ks:
        recall = mrr = ndcg = 0.0
        for qid in judged:
            ranking = run.get(qid, [])
            recall += recall_at_k(ranking, qrels[qid], k)
            mrr += mrr_at_k(ranking, qrels[qid], k)
            ndcg += ndcg_at_k(ranking, qrels[qid], k)
        n = len(judged)
        metrics[f"recall@{k}"] = recall / n
        metrics[f"mrr@{k}"] = mrr / n
        metrics[f"ndcg@{k}"] = ndcg / n
    return metrics
