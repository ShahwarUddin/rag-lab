"""YAML configuration of a whole RAG experiment (``rag-lab run --config``).

An experiment fixes one dataset (and chunking), defines retrievers exactly as a
retrieval evaluation does, adds generators and an optional judge, and runs every
``pipeline`` (retriever x generator pair) on the same queries.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_lab.eval.config import (
    ChunkerConfig,
    DatasetConfig,
    RetrieverConfig,
    check_retriever_references,
)

# BEIR SciFact queries are claims, not questions; asked verbatim, models abstain on
# about half of them. Datasets missing here are asked verbatim.
DEFAULT_QUESTION_TEMPLATES: dict[str, str] = {
    "scifact": (
        "Is the following scientific claim supported or refuted by the passages? "
        "Answer and explain briefly. Claim: {query}"
    ),
}

# Fields that change where or how fast a run happens but not what it computes.
_NOT_HASHED = {"output_dir", "cache_dir", "workers"}


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GeneratorConfig(_Strict):
    """A chat model on an OpenAI-compatible endpoint, with generator keyword parameters."""

    name: str
    provider: str = "vllm"
    model: str
    base_url: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class JudgeConfig(_Strict):
    """The LLM judge scoring every answer for faithfulness and relevance."""

    provider: str = "vllm"
    model: str
    base_url: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class PipelineConfig(_Strict):
    """One retriever feeding one generator."""

    retriever: str
    generator: str

    @property
    def name(self) -> str:
        """``retriever -> generator``, as shown in reports."""
        return f"{self.retriever} -> {self.generator}"


class ExperimentConfig(_Strict):
    """A RAG experiment: retrieval, generation and judging on one fixed query set."""

    name: str
    dataset: DatasetConfig
    chunker: ChunkerConfig | None = None
    question_template: str | None = Field(
        default=None,
        description="'{query}' is replaced by the query text; None uses the dataset default",
    )
    retrievers: list[RetrieverConfig] = Field(min_length=1)
    generators: list[GeneratorConfig] = Field(min_length=1)
    pipelines: list[PipelineConfig] | None = Field(
        default=None, description="None runs every retriever with every generator"
    )
    top_k: int = Field(default=5, ge=1, description="chunks shown to the generator")
    judge: JudgeConfig | None = None
    workers: int = Field(default=1, ge=1, description="concurrent queries per pipeline")
    cache_dir: Path | None = Field(
        default=Path("runs/cache"), description="embeddings, answers and judgements; None is off"
    )
    output_dir: Path = Path("runs")

    @model_validator(mode="after")
    def _check(self) -> ExperimentConfig:
        retrievers = check_retriever_references(self.retrievers)
        generators = [g.name for g in self.generators]
        if len(set(generators)) != len(generators):
            raise ValueError(f"duplicate generator names in {generators}")
        for p in self.pipelines or []:
            if p.retriever not in retrievers:
                raise ValueError(f"pipeline retriever {p.retriever!r} is not defined")
            if p.generator not in generators:
                raise ValueError(f"pipeline generator {p.generator!r} is not defined")
        names = [p.name for p in self.resolved_pipelines]
        if len(set(names)) != len(names):
            raise ValueError("duplicate pipelines")
        if self.question_template is not None and "{query}" not in self.question_template:
            raise ValueError("question_template must contain '{query}'")
        return self

    @property
    def resolved_pipelines(self) -> list[PipelineConfig]:
        """The configured pipelines, or every retriever x generator pair."""
        if self.pipelines is not None:
            return list(self.pipelines)
        return [
            PipelineConfig(retriever=r.name, generator=g.name)
            for r in self.retrievers
            for g in self.generators
        ]

    @property
    def template(self) -> str:
        """The question template in effect for this dataset."""
        if self.question_template is not None:
            return self.question_template
        return DEFAULT_QUESTION_TEMPLATES.get(self.dataset.name, "{query}")

    def question(self, query: str) -> str:
        """The question sent to the generator for ``query``."""
        return self.template.replace("{query}", query.strip())

    def config_hash(self) -> str:
        """A short stable hash of everything that affects the results."""
        # the effective template counts, so changing a dataset default changes the hash
        data = self.model_dump_json(exclude=_NOT_HASHED) + self.template
        return hashlib.sha256(data.encode("utf-8")).hexdigest()[:12]

    @classmethod
    def from_yaml(cls, path: Path) -> ExperimentConfig:
        """Parse and validate a YAML config file."""
        return cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
