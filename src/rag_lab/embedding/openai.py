"""OpenAI embedding models (``text-embedding-3-small`` / ``-large``); needs ``OPENAI_API_KEY``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from rag_lab.embedding.base import Vectors, batched, l2_normalize
from rag_lab.env import require_api_key

NATIVE_DIMS: dict[str, int] = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}


class OpenAIEmbedder:
    """Embeddings from the OpenAI API.

    Construction raises :class:`rag_lab.env.MissingAPIKeyError` when no key
    is configured, so callers can skip this embedder cleanly. ``dimensions``
    asks the API for shortened vectors (Matryoshka truncation).
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        dimensions: int | None = None,
        batch_size: int = 256,
        client: Any | None = None,
    ) -> None:
        """Create the embedder; ``client`` may inject an ``openai.OpenAI``-like object."""
        if model not in NATIVE_DIMS and dimensions is None:
            raise ValueError(f"unknown model {model!r}: pass dimensions explicitly")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model = model
        self.dimensions = dimensions
        self.batch_size = batch_size
        if client is None:
            from openai import OpenAI

            client = OpenAI(api_key=require_api_key("OPENAI_API_KEY"))
        self._client = client

    @property
    def dim(self) -> int:
        """Requested or native dimension of the model."""
        return self.dimensions or NATIVE_DIMS[self.model]

    @property
    def cache_key(self) -> str:
        """Model name and dimension."""
        return f"openai|{self.model}|dim={self.dim}"

    def _embed(self, texts: Sequence[str]) -> Vectors:
        rows: list[list[float]] = []
        extra: dict[str, Any] = {"dimensions": self.dimensions} if self.dimensions else {}
        for batch in batched(texts, self.batch_size):
            # The API rejects empty strings; a single space embeds "nothing".
            inputs = [t if t.strip() else " " for t in batch]
            response = self._client.embeddings.create(model=self.model, input=inputs, **extra)
            data = sorted(response.data, key=lambda d: d.index)
            rows.extend(d.embedding for d in data)
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.asarray(rows, dtype=np.float32))

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Embed queries (OpenAI models use no query prefix)."""
        return self._embed(texts)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed documents."""
        return self._embed(texts)
