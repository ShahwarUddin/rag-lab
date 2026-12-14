"""A model-free bag-of-words embedder (feature hashing) for tests and offline smoke runs."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from rag_lab.embedding.base import Vectors, l2_normalize
from rag_lab.index.bm25 import simple_tokenize


class HashingEmbedder:
    """Hashes each token into one of ``dim`` buckets and L2-normalises the counts.

    Cosine similarity then approximates term overlap, which is enough to make
    end-to-end runs meaningful without a model. Queries and documents share
    one space; it is a baseline and a test double, not a competitive embedder.
    """

    def __init__(self, dim: int = 256) -> None:
        """Embed into ``dim`` hash buckets."""
        if dim < 1:
            raise ValueError("dim must be >= 1")
        self._dim = dim

    @property
    def dim(self) -> int:
        """Number of hash buckets."""
        return self._dim

    @property
    def cache_key(self) -> str:
        """Identifies the bucket count and the tokenizer version."""
        return f"hashing|dim={self._dim}|tok=simple-v1"

    def _embed(self, texts: Sequence[str]) -> Vectors:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in simple_tokenize(text):
                digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
                out[row, int.from_bytes(digest, "little") % self._dim] += 1.0
        return l2_normalize(out)

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Embed queries."""
        return self._embed(texts)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed documents."""
        return self._embed(texts)
