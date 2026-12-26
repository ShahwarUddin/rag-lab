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

from rag_lab.agent.loop import AgentConfig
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
    """One retriever feeding one generator, directly or through the agent loop.

    With an ``agent`` section the pipeline runs :class:`rag_lab.agent.Agent` over the
    retriever: ``chat`` names the generator whose model makes the planning and
    citation-check calls (default: the pipeline's own generator).
    """

    retriever: str
    generator: str
    agent: AgentConfig | None = None
    chat: str | None = None
    label: str | None = Field(default=None, description="report name instead of the default")

    @property
    def name(self) -> str:
        """``retriever -> generator`` (plus `` (agent)``), or ``label``, as shown in reports."""
        if self.label is not None:
            return self.label
        base = f"{self.retriever} -> {self.generator}"
        return f"{base} (agent)" if self.agent is not None else base

    @property
    def chat_generator(self) -> str:
        """The generator whose model serves the agent's planning and checking calls."""
        return self.chat or self.generator


ANSWER_METRICS = ("faithfulness", "relevance", "answered")


class AnswerSignificanceConfig(_Strict):
    """Paired per-query tests of every pipeline against ``baseline`` on answer metrics.

    ``answered`` is 1 for an answer and 0 for an abstention; ``relevance`` counts an
    abstention as judged (usually 0); ``faithfulness`` pairs only queries where both
    answers make a claim. The judge metrics need a ``judge`` section.
    """

    baseline: str
    metrics: list[str] = Field(default_factory=lambda: list(ANSWER_METRICS), min_length=1)
    resamples: int = Field(default=10_000, ge=1)
    seed: int = 0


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
    significance: AnswerSignificanceConfig | None = Field(
        default=None, description="paired tests against a baseline pipeline; off when None"
    )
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
            if p.chat is not None and p.agent is None:
                raise ValueError(f"pipeline {p.name!r} names a chat model but has no agent")
            if p.chat is not None and p.chat not in generators:
                raise ValueError(f"pipeline chat model {p.chat!r} is not a defined generator")
            if p.agent is not None and p.agent.max_contexts != self.top_k:
                # the answer and the retrieval metrics must see as many chunks as plain runs
                raise ValueError(
                    f"pipeline {p.name!r}: agent max_contexts {p.agent.max_contexts} "
                    f"must equal top_k {self.top_k}"
                )
        names = [p.name for p in self.resolved_pipelines]
        if len(set(names)) != len(names):
            raise ValueError("duplicate pipelines")
        if self.significance is not None:
            sig = self.significance
            if sig.baseline not in names:
                raise ValueError(f"significance baseline {sig.baseline!r} is not a pipeline")
            unknown = [m for m in sig.metrics if m not in ANSWER_METRICS]
            if unknown:
                raise ValueError(f"unknown answer metrics {unknown}; use {list(ANSWER_METRICS)}")
            if self.judge is None and set(sig.metrics) - {"answered"}:
                raise ValueError("faithfulness and relevance tests need a judge section")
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
