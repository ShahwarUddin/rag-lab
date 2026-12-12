import hashlib
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from rag_lab.embedding import CachedEmbedder, available_embedders, get_embedder, l2_normalize
from rag_lab.embedding.base import batched
from rag_lab.embedding.openai import OpenAIEmbedder
from rag_lab.env import MissingAPIKeyError, get_api_key, require_api_key


class HashEmbedder:
    """Deterministic toy embedder that records every text it is asked to embed."""

    def __init__(self, dim: int = 8) -> None:
        self._dim = dim
        self.calls: list[tuple[str, list[str]]] = []

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def cache_key(self) -> str:
        return f"hash|{self._dim}"

    def _vec(self, text: str) -> np.ndarray:
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)
        return np.random.default_rng(seed).normal(size=self._dim).astype(np.float32)

    def embed_queries(self, texts: Sequence[str]) -> np.ndarray:
        self.calls.append(("query", list(texts)))
        return np.stack([self._vec("q:" + t) for t in texts])

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        self.calls.append(("document", list(texts)))
        return np.stack([self._vec("d:" + t) for t in texts])


# --- helpers ----------------------------------------------------------------


def test_l2_normalize_and_zero_rows() -> None:
    out = l2_normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 0.0]])


def test_batched() -> None:
    assert batched(["a", "b", "c"], 2) == [["a", "b"], ["c"]]
    assert batched([], 2) == []
    with pytest.raises(ValueError):
        batched(["a"], 0)


# --- cache ------------------------------------------------------------------


def test_cache_only_computes_missing_texts_and_keeps_order(tmp_path: Path) -> None:
    inner = HashEmbedder()
    cached = CachedEmbedder(inner, tmp_path)
    first = cached.embed_documents(["a", "b"])
    both = cached.embed_documents(["b", "c", "a", "c"])
    assert inner.calls == [("document", ["a", "b"]), ("document", ["c"])]
    np.testing.assert_array_equal(both[0], first[1])
    np.testing.assert_array_equal(both[2], first[0])
    np.testing.assert_array_equal(both[1], both[3])
    assert (cached.hits, cached.misses) == (3, 3)


def test_cache_separates_queries_from_documents(tmp_path: Path) -> None:
    inner = HashEmbedder()
    cached = CachedEmbedder(inner, tmp_path)
    q = cached.embed_queries(["same"])
    d = cached.embed_documents(["same"])
    assert len(inner.calls) == 2
    assert not np.array_equal(q, d)


def test_cache_persists_across_instances_and_shards(tmp_path: Path) -> None:
    texts = [f"t{i}" for i in range(5)]
    first = CachedEmbedder(HashEmbedder(), tmp_path, shard_size=2).embed_documents(texts)
    shards = list(next(tmp_path.iterdir()).glob("*.npz"))
    assert len(shards) == 3
    inner = HashEmbedder()
    reloaded = CachedEmbedder(inner, tmp_path)
    assert len(reloaded) == 5
    np.testing.assert_array_equal(reloaded.embed_documents(texts), first)
    assert inner.calls == []


def test_cache_is_namespaced_by_embedder(tmp_path: Path) -> None:
    CachedEmbedder(HashEmbedder(dim=8), tmp_path).embed_documents(["x"])
    other = HashEmbedder(dim=4)
    out = CachedEmbedder(other, tmp_path).embed_documents(["x"])
    assert out.shape == (1, 4)
    assert len(other.calls) == 1
    assert len(list(tmp_path.iterdir())) == 2


def test_cache_empty_input(tmp_path: Path) -> None:
    out = CachedEmbedder(HashEmbedder(), tmp_path).embed_queries([])
    assert out.shape == (0, 8)
    assert not any(tmp_path.iterdir())


# --- OpenAI (fake client) ---------------------------------------------------


class _FakeEmbeddings:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        n = len(kwargs["input"])
        # answer out of order to check that rows are re-sorted by index
        data = [SimpleNamespace(index=i, embedding=[float(i + 1), 0.0, 0.0]) for i in range(n)]
        return SimpleNamespace(data=list(reversed(data)))


def test_openai_embedder_batches_and_sorts() -> None:
    fake = _FakeEmbeddings()
    emb = OpenAIEmbedder(
        "text-embedding-3-small",
        dimensions=3,
        batch_size=2,
        client=SimpleNamespace(embeddings=fake),
    )
    out = emb.embed_documents(["a", "", "c"])
    assert [r["input"] for r in fake.requests] == [["a", " "], ["c"]]
    assert fake.requests[0]["dimensions"] == 3
    np.testing.assert_allclose(out, [[1, 0, 0], [1, 0, 0], [1, 0, 0]])
    assert emb.dim == 3
    assert emb.cache_key == "openai|text-embedding-3-small|dim=3"


def test_openai_embedder_without_key(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(MissingAPIKeyError):
        OpenAIEmbedder()


# --- env and registry -------------------------------------------------------


def test_api_keys_from_env_and_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RAG_LAB_TEST_KEY", raising=False)
    assert get_api_key("RAG_LAB_TEST_KEY") is None
    (tmp_path / ".env").write_text("RAG_LAB_TEST_KEY=from-file\n", encoding="utf-8")
    assert require_api_key("RAG_LAB_TEST_KEY") == "from-file"
    monkeypatch.setenv("RAG_LAB_TEST_KEY", "from-env")
    assert require_api_key("RAG_LAB_TEST_KEY") == "from-env"
    monkeypatch.setenv("RAG_LAB_TEST_KEY", "  ")
    assert get_api_key("RAG_LAB_TEST_KEY") is None


def test_registry() -> None:
    assert "bge-m3" in available_embedders()
    with pytest.raises(KeyError):
        get_embedder("word2vec")


# --- real models (offline cache, GPU if available) --------------------------


@pytest.mark.integration
@pytest.mark.parametrize("name", ["bge-m3", "e5-large-v2"])
def test_local_models_rank_related_text_higher(name: str, tmp_path: Path) -> None:
    emb = get_embedder(name, cache_dir=tmp_path, batch_size=4)
    assert emb.dim == 1024
    q = emb.embed_queries(["How do vaccines work?"])
    d = emb.embed_documents(
        [
            "Vaccines train the immune system with weakened antigens.",
            "The stock market closed higher on Friday.",
        ]
    )
    assert d.shape == (2, 1024)
    np.testing.assert_allclose(np.linalg.norm(d, axis=1), 1.0, rtol=1e-3)
    scores = d @ q[0]
    assert scores[0] > scores[1]
