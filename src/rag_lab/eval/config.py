"""YAML configuration for retrieval evaluation runs (``rag-lab eval retrieval``)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_lab.eval.significance import parse_metric


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DatasetConfig(_Strict):
    """Which dataset and split to evaluate on, with optional size limits for fast runs."""

    name: str
    split: str = "test"
    limit: int | None = Field(default=None, ge=0)
    corpus_limit: int | None = Field(default=None, ge=0)


class ChunkerConfig(_Strict):
    """A registered chunker and its keyword parameters."""

    name: str
    params: dict[str, int | str] = Field(default_factory=dict)
    prepend_title: bool = Field(
        default=True,
        description="prefix each chunk with its document title, as whole documents are indexed",
    )


class BM25Config(_Strict):
    """A BM25 retriever."""

    type: Literal["bm25"]
    name: str
    k1: float = 0.9
    b: float = 0.4


class DenseConfig(_Strict):
    """A dense retriever: a registered embedder plus an exact cosine index."""

    type: Literal["dense"]
    name: str
    embedder: str
    params: dict[str, Any] = Field(default_factory=dict)


class HybridConfig(_Strict):
    """Reciprocal rank fusion of retrievers defined earlier in the same config."""

    type: Literal["hybrid"]
    name: str
    components: list[str] = Field(min_length=1)
    weights: list[float] | None = None
    rrf_k: int = Field(default=60, ge=0)
    candidates: int = Field(default=100, ge=1)

    @model_validator(mode="after")
    def _weights_match(self) -> HybridConfig:
        if self.weights is not None and len(self.weights) != len(self.components):
            raise ValueError(f"{len(self.components)} components but {len(self.weights)} weights")
        return self


class RerankConfig(_Strict):
    """Rerank the top ``candidates`` of a retriever defined earlier in the same config."""

    type: Literal["rerank"]
    name: str
    component: str
    reranker: str
    params: dict[str, Any] = Field(default_factory=dict)
    candidates: int = Field(default=100, ge=1)


class SignificanceConfig(_Strict):
    """Compare every retriever with ``baseline`` using paired per-query tests."""

    baseline: str
    metric: str = "ndcg@10"
    resamples: int = Field(default=10_000, ge=1)
    seed: int = 0


RetrieverConfig = Annotated[
    BM25Config | DenseConfig | HybridConfig | RerankConfig, Field(discriminator="type")
]


def check_retriever_references(
    retrievers: list[BM25Config | DenseConfig | HybridConfig | RerankConfig],
) -> set[str]:
    """Check names are unique and refer only to earlier retrievers; return the names."""
    seen: set[str] = set()
    for retriever in retrievers:
        if retriever.name in seen:
            raise ValueError(f"duplicate retriever name {retriever.name!r}")
        refs: list[str] = []
        if isinstance(retriever, HybridConfig):
            refs = retriever.components
        elif isinstance(retriever, RerankConfig):
            refs = [retriever.component]
        unknown = [c for c in refs if c not in seen]
        if unknown:
            raise ValueError(
                f"{retriever.type} {retriever.name!r} refers to {unknown}, "
                "which must be defined earlier in the list"
            )
        seen.add(retriever.name)
    return seen


class RetrievalEvalConfig(_Strict):
    """A retrieval benchmark: one dataset, several retrievers, the same metrics for all."""

    name: str
    dataset: DatasetConfig
    chunker: ChunkerConfig | None = Field(
        default=None, description="None indexes each document whole, as 'title text' (BEIR)"
    )
    retrievers: list[RetrieverConfig] = Field(min_length=1)
    ks: list[int] = Field(default_factory=lambda: [1, 5, 10, 100], min_length=1)
    candidates: int | None = Field(
        default=None, ge=1, description="chunks fetched per query; defaults to max(ks)"
    )
    significance: SignificanceConfig | None = Field(
        default=None, description="paired tests against a baseline retriever; off when None"
    )
    cache_dir: Path | None = Field(default=Path("runs/cache/embeddings"))
    output_dir: Path = Path("runs")

    @model_validator(mode="after")
    def _check_references(self) -> RetrievalEvalConfig:
        if any(k < 1 for k in self.ks):
            raise ValueError("every k must be >= 1")
        seen = check_retriever_references(self.retrievers)
        if self.significance is not None:
            if self.significance.baseline not in seen:
                raise ValueError(
                    f"significance baseline {self.significance.baseline!r} is not a retriever"
                )
            _, k = parse_metric(self.significance.metric)
            if k not in self.ks:
                raise ValueError(f"significance metric cutoff {k} must be one of ks {self.ks}")
        return self

    @property
    def depth(self) -> int:
        """Number of chunks each retriever returns per query."""
        return self.candidates if self.candidates is not None else max(self.ks)

    @classmethod
    def from_yaml(cls, path: Path) -> RetrievalEvalConfig:
        """Parse and validate a YAML config file."""
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls.model_validate(data)
