"""The embedder protocol: separate entry points for queries and documents."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    """Maps texts to fixed-size float32 vectors.

    Queries and documents have separate methods because several models
    (e5, for example) expect different prefixes for the two sides.
    """

    @property
    def dim(self) -> int:
        """Length of every vector this embedder returns."""
        ...

    @property
    def cache_key(self) -> str:
        """A string that changes whenever the produced vectors would change.

        Used to namespace the on-disk embedding cache, so it must include the
        model name and any option that affects the output (prefixes, normalisation).
        """
        ...

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Embed search queries; returns an array of shape ``(len(texts), dim)``."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed passages to index; returns an array of shape ``(len(texts), dim)``."""
        ...


def l2_normalize(vectors: Vectors) -> Vectors:
    """Scale each row to unit length; zero rows stay zero."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True).astype(np.float32)
    norms[norms == 0] = 1.0
    out: Vectors = (vectors / norms).astype(np.float32, copy=False)
    return out


def batched(texts: Sequence[str], batch_size: int) -> list[Sequence[str]]:
    """Split ``texts`` into consecutive batches of at most ``batch_size``."""
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    return [texts[i : i + batch_size] for i in range(0, len(texts), batch_size)]
