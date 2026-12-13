"""Local embedding models through sentence-transformers, loaded from the offline HF cache."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from rag_lab.embedding.base import Vectors, l2_normalize


@dataclass(frozen=True)
class ModelPreset:
    """Known-good settings for a model: prefixes and a sensible max length."""

    model_id: str
    query_prefix: str = ""
    document_prefix: str = ""
    max_seq_length: int | None = None


PRESETS: dict[str, ModelPreset] = {
    "bge-m3": ModelPreset("BAAI/bge-m3", max_seq_length=512),
    "e5-large-v2": ModelPreset(
        "intfloat/e5-large-v2",
        query_prefix="query: ",
        document_prefix="passage: ",
        max_seq_length=512,
    ),
}


def default_device() -> str:
    """``"cuda"`` when a GPU is visible, otherwise ``"cpu"``."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class SentenceTransformerEmbedder:
    """Dense embeddings from a sentence-transformers model in the local HF cache.

    ``model`` is a preset name (``"bge-m3"``, ``"e5-large-v2"``) or a repo id.
    Nothing is downloaded: the snapshot is resolved with ``local_files_only``.
    Vectors are L2-normalised by default so dot product equals cosine.
    """

    def __init__(
        self,
        model: str = "bge-m3",
        device: str | None = None,
        batch_size: int = 32,
        normalize: bool = True,
        half: bool = True,
        query_prefix: str | None = None,
        document_prefix: str | None = None,
        max_seq_length: int | None = None,
    ) -> None:
        """Load ``model`` on ``device`` (GPU if available); fp16 when ``half`` and on GPU."""
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        preset = PRESETS.get(model, ModelPreset(model))
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.model_id = preset.model_id
        self.device = device or default_device()
        self.batch_size = batch_size
        self.normalize = normalize
        self.half = half and self.device.startswith("cuda")
        self.query_prefix = preset.query_prefix if query_prefix is None else query_prefix
        self.document_prefix = (
            preset.document_prefix if document_prefix is None else document_prefix
        )
        path = snapshot_download(self.model_id, local_files_only=True)
        model_kwargs: dict[str, Any] = {"torch_dtype": "float16"} if self.half else {}
        self._model = SentenceTransformer(
            path, device=self.device, local_files_only=True, model_kwargs=model_kwargs
        )
        self._model.default_prompt_name = None  # prefixes are applied explicitly below
        length = max_seq_length if max_seq_length is not None else preset.max_seq_length
        if length is not None:
            self._model.max_seq_length = length
        self.max_seq_length = int(self._model.max_seq_length)
        dim = self._model.get_embedding_dimension()
        if dim is None:
            raise ValueError(f"{self.model_id} does not report an embedding dimension")
        self._dim = int(dim)

    @property
    def dim(self) -> int:
        """Embedding dimension reported by the model."""
        return self._dim

    @property
    def cache_key(self) -> str:
        """Model id plus every option that changes the vectors."""
        return (
            f"st|{self.model_id}|q={self.query_prefix!r}|d={self.document_prefix!r}"
            f"|norm={self.normalize}|fp16={self.half}|max={self.max_seq_length}"
        )

    def _encode(self, texts: Sequence[str], prefix: str) -> Vectors:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        out = self._model.encode(
            [prefix + t for t in texts],
            batch_size=self.batch_size,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(out, dtype=np.float32)
        return l2_normalize(vectors) if self.normalize else vectors

    def embed_queries(self, texts: Sequence[str]) -> Vectors:
        """Embed queries with the model's query prefix."""
        return self._encode(texts, self.query_prefix)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed documents with the model's document prefix."""
        return self._encode(texts, self.document_prefix)
