"""Retrieval metrics checked against values computed by hand.

Shared example: ranking [a, b, c, d], qrels {b: 2, d: 1, e: 1}.
Relevant = {b, d, e}; b is at rank 2, d at rank 4, e never retrieved.
"""

import math

import pytest

from rag_lab.eval.retrieval import (
    evaluate_retrieval,
    mrr_at_k,
    ndcg_at_k,
    ranked_doc_ids,
    recall_at_k,
)
from rag_lab.models import Chunk, RetrievedChunk

RANKING = ["a", "b", "c", "d"]
QRELS = {"b": 2, "d": 1, "e": 1}


def _hit(doc_id: str, rank: int) -> RetrievedChunk:
    chunk = Chunk(id=f"{doc_id}-{rank}", doc_id=doc_id, text="x", position=0)
    return RetrievedChunk(chunk=chunk, score=1.0 / rank, rank=rank)


@pytest.mark.parametrize(("k", "expected"), [(1, 0.0), (2, 1 / 3), (3, 1 / 3), (4, 2 / 3)])
def test_recall_at_k(k: int, expected: float) -> None:
    assert recall_at_k(RANKING, QRELS, k) == pytest.approx(expected)


@pytest.mark.parametrize(("k", "expected"), [(1, 0.0), (2, 0.5), (10, 0.5)])
def test_mrr_at_k(k: int, expected: float) -> None:
    assert mrr_at_k(RANKING, QRELS, k) == pytest.approx(expected)


def test_ndcg_at_4_hand_computed() -> None:
    dcg = 2 / math.log2(3) + 1 / math.log2(5)
    idcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert ndcg_at_k(RANKING, QRELS, 4) == pytest.approx(dcg / idcg)
    assert ndcg_at_k(RANKING, QRELS, 4) == pytest.approx(0.5405858, abs=1e-6)


def test_ndcg_ideal_is_cut_at_k() -> None:
    # Only one slot: the ideal top-1 has grade 2, we retrieved grade 2 at rank 1.
    assert ndcg_at_k(["b", "a"], QRELS, 1) == pytest.approx(1.0)


def test_perfect_ranking_scores_one() -> None:
    ranking = ["b", "d", "e"]
    assert recall_at_k(ranking, QRELS, 3) == 1.0
    assert mrr_at_k(ranking, QRELS, 3) == 1.0
    assert ndcg_at_k(ranking, QRELS, 3) == pytest.approx(1.0)


def test_zero_grade_is_not_relevant() -> None:
    qrels = {"a": 0, "b": 1}
    assert mrr_at_k(["a", "b"], qrels, 2) == 0.5
    assert recall_at_k(["a"], qrels, 1) == 0.0
    assert ndcg_at_k(["a"], qrels, 1) == 0.0


def test_no_relevant_docs_and_empty_ranking_score_zero() -> None:
    for metric in (recall_at_k, mrr_at_k, ndcg_at_k):
        assert metric(RANKING, {}, 5) == 0.0
        assert metric([], QRELS, 5) == 0.0


def test_k_must_be_positive() -> None:
    with pytest.raises(ValueError):
        recall_at_k(RANKING, QRELS, 0)
    with pytest.raises(ValueError):
        evaluate_retrieval({}, {"q": QRELS}, ks=(0,))


def test_ranked_doc_ids_dedupes_chunks_and_sorts_by_rank() -> None:
    hits = [_hit("b", 3), _hit("a", 1), _hit("a", 2), _hit("c", 4)]
    assert ranked_doc_ids(hits) == ["a", "b", "c"]


def test_evaluate_retrieval_averages_over_judged_queries() -> None:
    run = {"q1": RANKING, "q2": ["x"], "q3": ["a"]}
    qrels = {"q1": QRELS, "q2": {"x": 1}, "q3": {"a": 0}, "q4": {"y": 1}}
    # q3 has no relevant docs -> skipped; q4 is missing from the run -> scores 0.
    result = evaluate_retrieval(run, qrels, ks=(1, 4))
    assert set(result) == {"recall@1", "mrr@1", "ndcg@1", "recall@4", "mrr@4", "ndcg@4"}
    assert result["mrr@1"] == pytest.approx((0 + 1 + 0) / 3)
    assert result["recall@4"] == pytest.approx((2 / 3 + 1 + 0) / 3)
    assert result["ndcg@4"] == pytest.approx((0.5405858 + 1 + 0) / 3, abs=1e-6)


def test_evaluate_retrieval_without_judgements_returns_zeros() -> None:
    assert evaluate_retrieval({"q": ["a"]}, {}, ks=(5,)) == {
        "recall@5": 0.0,
        "mrr@5": 0.0,
        "ndcg@5": 0.0,
    }
