"""An exact in-memory dense index: cosine similarity with numpy, saved as .npy + JSONL."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from rag_lab.index.base import check_k
from rag_lab.models import Chunk, RetrievedChunk

_VECTORS = "vectors.npy"
_CHUNKS = "chunks.jsonl"
_META = "meta.json"


def _normalize(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(matrix, axis=-1, keepdims=True).astype(np.float32)
    norms[norms == 0] = 1.0
    out: NDArray[np.float32] = (matrix / norms).astype(np.float32, copy=False)
    return out


class DenseIndex:
    """Brute-force cosine search over chunk embeddings.

    Vectors are L2-normalised on insertion, so a dot product is a cosine
    similarity; zero vectors stay zero and score 0 against everything.
    Exact search is fast enough for BEIR-sized corpora (fiqa: 57k chunks).
    """

    def __init__(self, dim: int, metadata: dict[str, str] | None = None) -> None:
        """Create an empty index for ``dim``-dimensional vectors.

        ``metadata`` (for example the embedding model name) is saved alongside
        the vectors so a loaded index can be checked against the embedder.
        """
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self.dim = dim
        self.metadata = dict(metadata or {})
        self.chunks: list[Chunk] = []
        self._vectors: NDArray[np.float32] = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        """Number of indexed chunks."""
        return len(self.chunks)

    def add(self, chunks: Sequence[Chunk], vectors: ArrayLike) -> None:
        """Append ``chunks`` with their embeddings (one row per chunk)."""
        matrix = np.asarray(vectors, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {matrix.shape}")
        if matrix.shape[0] != len(chunks):
            raise ValueError(f"{len(chunks)} chunks but {matrix.shape[0]} vectors")
        self.chunks.extend(chunks)
        self._vectors = np.concatenate([self._vectors, _normalize(matrix)])

    def search_vector(self, query_vector: ArrayLike, k: int = 10) -> list[RetrievedChunk]:
        """Top ``k`` chunks by cosine similarity to ``query_vector``; ties keep insert order."""
        check_k(k)
        q = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if q.shape[0] != self.dim:
            raise ValueError(f"expected a query vector of length {self.dim}, got {q.shape[0]}")
        if not self.chunks:
            return []
        scores = self._vectors @ _normalize(q)
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k] if k < len(scores) else np.arange(len(scores))
        top = top[np.lexsort((top, -scores[top]))]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), rank=r)
            for r, i in enumerate(top, start=1)
        ]

    def save(self, directory: Path) -> None:
        """Write vectors, chunks and metadata into ``directory`` (created if missing)."""
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / _VECTORS, self._vectors, allow_pickle=False)
        with (directory / _CHUNKS).open("w", encoding="utf-8") as fh:
            for chunk in self.chunks:
                fh.write(chunk.model_dump_json() + "\n")
        meta = {"dim": self.dim, "count": len(self.chunks), "metadata": self.metadata}
        (directory / _META).write_text(json.dumps(meta, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory: Path) -> DenseIndex:
        """Load an index written by :meth:`save`."""
        meta = json.loads((directory / _META).read_text(encoding="utf-8"))
        index = cls(dim=int(meta["dim"]), metadata=meta.get("metadata", {}))
        vectors = np.load(directory / _VECTORS, allow_pickle=False).astype(np.float32)
        with (directory / _CHUNKS).open(encoding="utf-8") as fh:
            chunks = [Chunk.model_validate_json(line) for line in fh if line.strip()]
        if len(chunks) != vectors.shape[0] or len(chunks) != int(meta["count"]):
            raise ValueError(f"corrupt index in {directory}: chunk and vector counts differ")
        index.chunks = chunks
        index._vectors = vectors
        return index
