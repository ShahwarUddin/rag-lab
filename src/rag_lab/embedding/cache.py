"""A disk cache for embeddings keyed by embedder + text hash.

Layout: ``<root>/<sanitised cache_key>/<shard>.npz``, where every shard holds
``keys`` (hex SHA-256 of ``"<side>\\0<text>"``) and ``vectors``. Shards are only
ever added, never rewritten, so an interrupted run loses at most the batch it
was writing, and two runs never corrupt each other's files.
"""

from __future__ import annotations

import hashlib
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np

from rag_lab.embedding.base import Embedder, Vectors

Side = Literal["query", "document"]


def text_key(side: Side, text: str) -> str:
    """Cache key for one text on one side (query vs document)."""
    return hashlib.sha256(f"{side}\0{text}".encode()).hexdigest()


def _dirname(cache_key: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", cache_key)[:80]
    digest = hashlib.sha256(cache_key.encode()).hexdigest()[:12]
    return f"{slug}-{digest}"


class CachedEmbedder:
    """Wraps an :class:`Embedder` and only computes vectors it has not seen before."""

    def __init__(self, inner: Embedder, root: Path, shard_size: int = 4096) -> None:
        """Cache ``inner``'s vectors under ``root``; existing shards are loaded eagerly.

        New vectors are computed and written ``shard_size`` texts at a time, so
        an interrupted run keeps everything except the shard in progress.
        """
        if shard_size < 1:
            raise ValueError("shard_size must be >= 1")
        self.inner = inner
        self.shard_size = shard_size
        self.directory = root / _dirname(inner.cache_key)
        self._memory: dict[str, Vectors] = {}
        self.hits = 0
        self.misses = 0
        if self.directory.is_dir():
            for shard in sorted(self.directory.glob("*.npz")):
                with np.load(shard, allow_pickle=False) as data:
                    for key, vec in zip(data["keys"], data["vectors"], strict=True):
                        self._memory[str(key)] = vec.astype(np.float32)

    @property
    def dim(self) -> int:
        """Dimension of the wrapped embedder."""
        return self.inner.dim

    @property
    def cache_key(self) -> str:
        """Same key as the wrapped embedder: caching does not change the vectors."""
        return self.inner.cache_key

    def __len__(self) -> int:
        """Number of cached vectors."""
        return len(self._memory)

    def _embed(self, side: Side, texts: Sequence[str]) -> Vectors:
        keys = [text_key(side, t) for t in texts]
        missing: dict[str, str] = {}
        for key, text in zip(keys, texts, strict=True):
            if key not in self._memory:
                missing.setdefault(key, text)
        self.misses += len(missing)
        self.hits += len(keys) - len(missing)
        fn = self.inner.embed_queries if side == "query" else self.inner.embed_documents
        items = list(missing.items())
        for i in range(0, len(items), self.shard_size):
            part = items[i : i + self.shard_size]
            new = np.asarray(fn([t for _, t in part]), dtype=np.float32)
            if new.shape != (len(part), self.dim):
                raise ValueError(f"embedder returned shape {new.shape} for {len(part)} texts")
            self._write([k for k, _ in part], new)
            for (key, _), vec in zip(part, new, strict=True):
                self._memory[key] = vec
        if not keys:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._memory[k] for k in keys])

    def _write(self, keys: list[str], vectors: Vectors) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        (self.directory / "cache_key.txt").write_text(self.cache_key + "\n", encoding="utf-8")
        name = uuid.uuid4().hex
        tmp = self.directory / f"{name}.partial"
        with tmp.open("wb") as fh:
            np.savez(fh, keys=np.array(keys), vectors=vectors)
        tmp.rename(self.directory / f"{name}.npz")

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Embed queries, reusing cached vectors."""
        return self._embed("query", texts)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed documents, reusing cached vectors."""
        return self._embed("document", texts)
