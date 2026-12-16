from collections.abc import Sequence
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_lab.eval.config import RetrievalEvalConfig
from rag_lab.eval.runner import run_retrieval_eval
from rag_lab.models import Chunk, RetrievedChunk
from rag_lab.rerank import RerankingRetriever, available_rerankers, get_reranker, rerank
from rag_lab.rerank.overlap import TermOverlapReranker


def _hits(*texts: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(
            chunk=Chunk(id=f"c{i}", doc_id=f"d{i}", text=t, position=0), score=10.0 - i, rank=i
        )
        for i, t in enumerate(texts, start=1)
    ]


class LengthReranker:
    """Prefers longer passages; records how many passages it saw."""

    def __init__(self) -> None:
        self.seen: list[int] = []

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        self.seen.append(len(passages))
        return [float(len(p)) for p in passages]


class ListRetriever:
    """Returns a fixed ranking, cut at k."""

    def __init__(self, hits: list[RetrievedChunk]) -> None:
        self.hits = hits
        self.asked: list[int] = []

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        self.asked.append(k)
        return self.hits[:k]


def test_rerank_orders_by_score_and_renumbers() -> None:
    out = rerank(LengthReranker(), "q", _hits("a", "ccc", "bb"))
    assert [h.chunk.text for h in out] == ["ccc", "bb", "a"]
    assert [h.rank for h in out] == [1, 2, 3]
    assert [h.score for h in out] == [3.0, 2.0, 1.0]
    assert [h.chunk.text for h in rerank(LengthReranker(), "q", _hits("a", "ccc", "bb"), k=1)] == [
        "ccc"
    ]
    assert rerank(LengthReranker(), "q", []) == []


def test_rerank_ties_keep_first_stage_order() -> None:
    hits = _hits("x", "y", "z")
    shuffled = [hits[2], hits[0], hits[1]]  # input order must not matter, ranks do
    out = rerank(TermOverlapReranker(), "nothing matches", shuffled)
    assert [h.chunk.text for h in out] == ["x", "y", "z"]


def test_rerank_rejects_wrong_score_count() -> None:
    class Broken:
        def score(self, query: str, passages: Sequence[str]) -> list[float]:
            return [1.0]

    with pytest.raises(ValueError, match="1 scores for 2"):
        rerank(Broken(), "q", _hits("a", "b"))
    with pytest.raises(ValueError):
        rerank(Broken(), "q", _hits("a"), k=0)


def test_reranking_retriever_reranks_head_and_keeps_tail() -> None:
    first = ListRetriever(_hits("a", "bbbb", "cc", "ddddd", "e"))
    reranker = LengthReranker()
    retriever = RerankingRetriever(first, reranker, candidates=3)
    out = retriever.search("q", k=5)
    assert [h.chunk.text for h in out] == ["bbbb", "cc", "a", "ddddd", "e"]
    assert [h.rank for h in out] == [1, 2, 3, 4, 5]
    assert reranker.seen == [3]  # only the head is scored
    # k below candidates: still fetch and rerank the full head, return the top k
    assert [h.chunk.text for h in retriever.search("q", k=1)] == ["bbbb"]
    assert first.asked == [5, 3]
    with pytest.raises(ValueError):
        RerankingRetriever(first, reranker, candidates=0)


def test_term_overlap_reranker() -> None:
    scores = TermOverlapReranker().score("index funds fees", ["Index funds", "fees", "nothing"])
    assert scores == pytest.approx([2 / 3, 1 / 3, 0.0])
    assert TermOverlapReranker().score("", ["a"]) == [0.0]


def test_registry() -> None:
    assert "bge-reranker-v2-m3" in available_rerankers()
    assert isinstance(get_reranker("overlap"), TermOverlapReranker)
    with pytest.raises(KeyError):
        get_reranker("nope")


def _config(**extra: object) -> dict[str, object]:
    return {
        "name": "t",
        "dataset": {"name": "synthetic"},
        "cache_dir": None,
        "ks": [1, 3, 5],
        "retrievers": [
            {"type": "bm25", "name": "bm25"},
            {
                "type": "rerank",
                "name": "bm25+overlap",
                "component": "bm25",
                "reranker": "overlap",
                "candidates": 3,
            },
        ],
        **extra,
    }


def test_config_rerank_references() -> None:
    cfg = RetrievalEvalConfig.model_validate(_config())
    assert cfg.retrievers[1].type == "rerank"
    bad = _config()
    bad["retrievers"] = list(reversed(bad["retrievers"]))  # type: ignore[call-overload]
    with pytest.raises(ValidationError, match="defined earlier"):
        RetrievalEvalConfig.model_validate(bad)


def test_runner_with_reranker(tmp_path: Path) -> None:
    cfg = RetrievalEvalConfig.model_validate(_config(output_dir=tmp_path))
    report = run_retrieval_eval(cfg)
    bm25, reranked = report.results
    assert reranked.name == "bm25+overlap"
    for qid, ranking in bm25.rankings.items():
        # only the top 3 are reordered; beyond that the first stage is kept
        assert set(reranked.rankings[qid][:3]) == set(ranking[:3])
        assert reranked.rankings[qid][3:] == ranking[3:]


@pytest.mark.integration
def test_cross_encoder_prefers_the_relevant_passage() -> None:
    reranker = get_reranker("bge-reranker-v2-m3", batch_size=4)
    scores = reranker.score(
        "what do giant pandas eat?",
        ["Paris is the capital of France.", "Giant pandas feed almost entirely on bamboo."],
    )
    assert scores[1] > scores[0]
