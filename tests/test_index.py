import math
from pathlib import Path

import numpy as np
import pytest

from rag_lab.index import (
    BM25Index,
    DenseIndex,
    HybridRetriever,
    reciprocal_rank_fusion,
    simple_tokenize,
)
from rag_lab.models import Chunk, RetrievedChunk


def _chunks(*texts: str) -> list[Chunk]:
    return [Chunk(id=f"c{i}", doc_id=f"d{i}", text=t, position=0) for i, t in enumerate(texts)]


def _ids(hits: list[RetrievedChunk]) -> list[str]:
    return [h.chunk.id for h in hits]


# --- BM25 -------------------------------------------------------------------


def test_tokenizer_handles_unicode_and_case() -> None:
    assert simple_tokenize("Größe, ÉCOLE & co-op!") == ["größe", "école", "co", "op"]


def test_bm25_matches_hand_computed_scores() -> None:
    index = BM25Index(_chunks("apple banana", "apple apple cherry", "durian"), k1=0.9, b=0.4)
    # N=3, df(apple)=2, avgdl=2
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    c0 = idf * 1 * 1.9 / (1 + 0.9 * (0.6 + 0.4 * 2 / 2))
    c1 = idf * 2 * 1.9 / (2 + 0.9 * (0.6 + 0.4 * 3 / 2))
    hits = index.search("Apple?", k=10)
    assert _ids(hits) == ["c1", "c0"]  # c2 has no matching term and is not returned
    assert hits[0].score == pytest.approx(c1)
    assert hits[1].score == pytest.approx(c0)
    assert [h.rank for h in hits] == [1, 2]


def test_bm25_rare_term_outweighs_common_term() -> None:
    index = BM25Index(_chunks("the cat", "the dog", "the bird", "the cat sat"))
    assert _ids(index.search("the dog", k=1)) == ["c1"]


def test_bm25_edge_cases() -> None:
    index = BM25Index(_chunks("same text", "same text", ""))
    assert _ids(index.search("same", k=5)) == ["c0", "c1"]  # tie keeps index order
    assert index.search("unknown words", k=5) == []
    assert index.search("", k=5) == []
    assert BM25Index([]).search("anything") == []
    with pytest.raises(ValueError):
        index.search("same", k=0)
    with pytest.raises(ValueError):
        BM25Index([], b=1.5)


def test_bm25_top_k_cut_breaks_ties_by_index_order() -> None:
    # c1 scores highest; c0, c2, c3, c4 tie below it, so the cut at k=3 falls inside the tie
    index = BM25Index(_chunks("x y", "x x y", "x y", "x y", "x y", "z"))
    assert _ids(index.search("x", k=3)) == ["c1", "c0", "c2"]
    assert _ids(index.search("x", k=10)) == ["c1", "c0", "c2", "c3", "c4"]


def test_bm25_top_k_matches_full_sort() -> None:
    texts = [" ".join(f"w{(i * j) % 7}" for j in range(1, 6 + i % 4)) for i in range(40)]
    index = BM25Index(_chunks(*texts))
    for query in ("w1 w3", "w0", "w2 w2 w5", "w6 w4 w1"):
        scores = index.scores(query)
        full = sorted((i for i in range(40) if scores[i] > 0), key=lambda i: (-scores[i], i))
        for k in (1, 3, 10, 50):
            assert _ids(index.search(query, k=k)) == [f"c{i}" for i in full[:k]]


# --- dense ------------------------------------------------------------------


def test_dense_cosine_ranking_and_scores() -> None:
    index = DenseIndex(dim=2, metadata={"model": "toy"})
    index.add(_chunks("x", "y", "xy"), [[2.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    hits = index.search_vector([1.0, 0.1], k=2)
    assert _ids(hits) == ["c0", "c2"]
    assert hits[0].score == pytest.approx(1 / math.sqrt(1.01))
    assert hits[1].score == pytest.approx(1.1 / math.sqrt(2) / math.sqrt(1.01))
    assert len(index.search_vector([0.0, 1.0], k=50)) == 3


def test_dense_validates_shapes_and_handles_empty() -> None:
    index = DenseIndex(dim=3)
    assert index.search_vector([1, 0, 0]) == []
    with pytest.raises(ValueError):
        index.add(_chunks("a"), [[1.0, 0.0]])
    with pytest.raises(ValueError):
        index.add(_chunks("a", "b"), [[1.0, 0.0, 0.0]])
    index.add(_chunks("a"), [[0.0, 0.0, 0.0]])  # zero vector must not produce NaN
    assert index.search_vector([1, 0, 0])[0].score == 0.0
    with pytest.raises(ValueError):
        index.search_vector([1, 0])


def test_dense_save_load_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    index = DenseIndex(dim=8, metadata={"model": "toy"})
    index.add(_chunks(*[f"t{i}" for i in range(20)]), rng.normal(size=(20, 8)))
    query = rng.normal(size=8)
    index.save(tmp_path / "idx")
    loaded = DenseIndex.load(tmp_path / "idx")
    assert loaded.metadata == {"model": "toy"}
    assert len(loaded) == 20
    assert loaded.search_vector(query, k=5) == index.search_vector(query, k=5)


# --- hybrid -----------------------------------------------------------------


def _ranking(*ids: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk=Chunk(id=i, doc_id=i, text=i, position=0), score=0.0, rank=r)
        for r, i in enumerate(ids, start=1)
    ]


def test_rrf_matches_hand_computed_scores() -> None:
    fused = reciprocal_rank_fusion([_ranking("a", "b", "c"), _ranking("b", "d")], k=10, rrf_k=60)
    assert _ids(fused) == ["b", "a", "d", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    assert fused[2].score == pytest.approx(1 / 62)
    assert [h.rank for h in fused] == [1, 2, 3, 4]


def test_rrf_weights_ties_and_validation() -> None:
    lists = [_ranking("a"), _ranking("b")]
    assert _ids(reciprocal_rank_fusion(lists)) == ["a", "b"]  # tie: first seen wins
    assert _ids(reciprocal_rank_fusion(lists, weights=[1.0, 2.0])) == ["b", "a"]
    assert _ids(reciprocal_rank_fusion(lists, k=1)) == ["a"]
    assert reciprocal_rank_fusion([]) == []
    with pytest.raises(ValueError):
        reciprocal_rank_fusion(lists, weights=[1.0])


class _Fixed:
    def __init__(self, *ids: str) -> None:
        self.ids = ids
        self.depths: list[int] = []

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        self.depths.append(k)
        return _ranking(*self.ids)[:k]


def test_hybrid_retriever_fuses_bm25_with_another_retriever() -> None:
    bm25 = BM25Index(_chunks("apple pie", "banana bread", "cherry tart"))
    other = _Fixed("c2", "c1")
    hybrid = HybridRetriever([bm25, other], candidates=50)
    hits = hybrid.search("banana", k=2)
    assert _ids(hits) == ["c1", "c2"]
    assert other.depths == [50]
    with pytest.raises(ValueError):
        HybridRetriever([])
