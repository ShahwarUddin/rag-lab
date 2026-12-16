"""Cross-encoder reranking with a sentence-transformers model from the offline HF cache."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

PRESETS: dict[str, str] = {"bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3"}


class CrossEncoderReranker:
    """Scores (query, passage) pairs jointly with a cross-encoder.

    ``model`` is a preset name (``"bge-reranker-v2-m3"``) or a repo id. Nothing
    is downloaded: the snapshot is resolved with ``local_files_only``. Scores are
    the model's raw logits, which is all a ranking needs.
    """

    def __init__(
        self,
        model: str = "bge-reranker-v2-m3",
        device: str | None = None,
        batch_size: int = 64,
        max_length: int = 512,
        half: bool = True,
    ) -> None:
        """Load ``model`` on ``device`` (GPU if available); fp16 when ``half`` and on GPU."""
        import torch
        from huggingface_hub import snapshot_download
        from sentence_transformers import CrossEncoder

        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if max_length < 1:
            raise ValueError("max_length must be >= 1")
        self.model_id = PRESETS.get(model, model)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        self.half = half and self.device.startswith("cuda")
        path = snapshot_download(self.model_id, local_files_only=True)
        model_kwargs: dict[str, Any] = {"torch_dtype": "float16"} if self.half else {}
        self._model = CrossEncoder(
            path,
            device=self.device,
            local_files_only=True,
            max_length=max_length,
            model_kwargs=model_kwargs,
            activation_fn=torch.nn.Identity(),
        )

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Raw relevance logits, one per passage."""
        if not passages:
            return []
        out = self._model.predict(
            [(query, p) for p in passages],
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(x) for x in out]
