from collections.abc import Sequence

import numpy as np
import pytest

from rag_lab.embedding import get_embedder
from rag_lab.embedding.hashing import HashingEmbedder
from rag_lab.index import DenseIndex, DenseRetriever
from rag_lab.models import Chunk


def _chunks(*texts: str) -> list[Chunk]:
    return [Chunk(id=f"c{i}", doc_id=f"d{i}", text=t, position=0) for i, t in enumerate(texts)]


class CountingEmbedder(HashingEmbedder):
    def __init__(self) -> None:
        super().__init__(dim=32)
        self.query_batches: list[list[str]] = []

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        self.query_batches.append(list(texts))
        return super().embed_queries(texts)


# --- hashing embedder -------------------------------------------------------


def test_hashing_embedder_is_deterministic_and_normalised() -> None:
    emb = get_embedder("hashing", dim=16)
    a = emb.embed_documents(["Apple pie", "apple PIE", ""])
    assert a.shape == (3, 16)
    np.testing.assert_allclose(a[0], a[1])
    assert np.linalg.norm(a[0]) == pytest.approx(1.0)
    assert not a[2].any()
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


# --- DenseRetriever ---------------------------------------------------------


def test_dense_retriever_ranks_by_term_overlap() -> None:
    chunks = _chunks("bond coupons maturity", "index fund fees", "glucose photosynthesis")
    retriever = DenseRetriever.build(HashingEmbedder(dim=256), chunks)
    hits = retriever.search("low fees of an index fund", k=2)
    assert hits[0].chunk.id == "c1"
    assert [h.rank for h in hits] == [1, 2]
    assert retriever.index.metadata["embedder"] == "hashing|dim=256|tok=simple-v1"


def test_dense_retriever_prepare_batches_and_memoises_queries() -> None:
    emb = CountingEmbedder()
    retriever = DenseRetriever.build(emb, _chunks("a b", "c d"))
    retriever.prepare(["q one", "q two", "q one"])
    retriever.search("q one")
    retriever.search("q two")
    retriever.search("q three")
    assert emb.query_batches == [["q one", "q two"], ["q three"]]


def test_dense_retriever_rejects_mismatched_index() -> None:
    with pytest.raises(ValueError, match="dim"):
        DenseRetriever(HashingEmbedder(dim=8), DenseIndex(dim=4))
    index = DenseIndex(dim=8, metadata={"embedder": "other-model"})
    with pytest.raises(ValueError, match="built with"):
        DenseRetriever(HashingEmbedder(dim=8), index)


def test_dense_retriever_on_empty_corpus() -> None:
    retriever = DenseRetriever.build(HashingEmbedder(dim=8), [])
    assert retriever.search("anything") == []
