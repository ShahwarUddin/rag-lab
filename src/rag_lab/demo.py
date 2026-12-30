"""The logic behind the demo app (``apps/demo.py``), kept free of any UI framework.

A :class:`DemoSession` loads the dataset and chunks of an experiment config
(``configs/rag_*.yaml``) once, builds retrievers and generators on first use, and
answers one question at a time through :class:`rag_lab.agent.Agent`:

- **plain** mode is the agent with ``decompose=False`` and ``max_rounds=1``, i.e.
  the experiment runner's pipeline (top ``top_k`` chunks, one generator call),
  plus the optional citation check;
- **agent** mode runs the full retrieve-read loop.

Either way the result carries the passages the answer was generated from, the
verifier's citation checks and the agent trace, so the app can show all three.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rag_lab.agent import Agent, AgentConfig, AgentTrace, ChatModel, ChatReply, CitationCheck
from rag_lab.agent.chat import OpenAICompatibleChat
from rag_lab.agent.loop import RepairMode
from rag_lab.datasets import load_dataset
from rag_lab.eval.config import HybridConfig, RerankConfig
from rag_lab.eval.runner import build_retriever, chunk_corpus
from rag_lab.experiment.config import ExperimentConfig, GeneratorConfig
from rag_lab.experiment.runner import GeneratorFactory, default_generator_factory
from rag_lab.generate import Answer, Generator
from rag_lab.generate.prompt import parse_citations
from rag_lab.index import Retriever
from rag_lab.models import Chunk, Query

ChatFactory = Callable[[GeneratorConfig], ChatModel]


def default_chat_factory(spec: GeneratorConfig) -> ChatModel:
    """The agent's planning and checking model: the generator's endpoint in JSON mode."""
    return OpenAICompatibleChat(model=spec.model, provider=spec.provider, base_url=spec.base_url)


def list_configs(config_dir: Path) -> list[Path]:
    """Experiment configs under ``config_dir`` (files that parse as one), sorted by name."""
    found = []
    for path in sorted(config_dir.glob("*.yaml")):
        try:
            ExperimentConfig.from_yaml(path)
        except (ValueError, TypeError, OSError, yaml.YAMLError):
            continue
        found.append(path)
    return found


@dataclass
class Passage:
    """One passage shown to the generator, as the app displays it."""

    number: int  # 1-based, as cited in the answer
    chunk: Chunk
    title: str | None
    cited: bool
    relevance: int | None = None  # qrels grade of its document; None for a free question
    supported: bool | None = None  # False if any citation of it was rejected, None if unchecked


@dataclass
class DemoResult:
    """One answered question: passages, answer, citation checks and trace."""

    question: str
    query: str
    mode: str
    retriever: str
    generator: str
    answer: Answer
    passages: list[Passage]
    checks: list[CitationCheck]
    trace: AgentTrace
    draft: Answer | None = None  # the first answer, when rejected citations were removed

    @property
    def relevant_in_context(self) -> int | None:
        """Passages from a relevant document (``None`` for a free question)."""
        grades = [p.relevance for p in self.passages]
        if all(g is None for g in grades):
            return None
        return sum(1 for g in grades if g)


def trace_rows(trace: AgentTrace) -> list[dict[str, Any]]:
    """One table row per trace step: kind, round, a one-line summary, latency and tokens."""
    rows = []
    for step in trace.steps:
        d = step.data
        if step.kind == "decompose":
            summary = "queries: " + "; ".join(d.get("queries", [])) if d.get("queries") else ""
        elif step.kind == "retrieve":
            summary = f"{d.get('query', '')!r}: {len(d.get('new_ids', []))} new passages"
        elif step.kind == "decide":
            if d.get("sufficient"):
                summary = "evidence suffices"
            elif d.get("query"):
                summary = f"follow up: {d['query']!r} (missing: {d.get('missing', '')})"
            else:
                summary = ""
        elif step.kind == "answer":
            summary = f"{len(d.get('context_ids', []))} passages in context"
        elif step.kind == "repair":
            summary = f"{d.get('mode', '')}: {len(d.get('dropped', []))} rejected citations removed"
        else:
            checks = d.get("checks", [])
            ok = sum(1 for c in checks if c.get("supported"))
            summary = f"{ok} of {len(checks)} citations supported"
        rows.append(
            {
                "step": step.kind,
                "round": step.round,
                "summary": f"error: {step.error}" if step.error else summary,
                "latency s": round(step.latency_s, 2),
                "tokens": step.prompt_tokens + step.completion_tokens,
            }
        )
    return rows


class DemoSession:
    """The dataset, chunks, retrievers and generators of one experiment config."""

    def __init__(
        self,
        config: ExperimentConfig,
        generator_factory: GeneratorFactory = default_generator_factory,
        chat_factory: ChatFactory = default_chat_factory,
    ) -> None:
        """Load and chunk the dataset now; retrievers and models are built on first use."""
        self.config = config
        ds = config.dataset
        dataset = load_dataset(
            ds.name, split=ds.split, limit=ds.limit, corpus_limit=ds.corpus_limit
        )
        self.queries: list[Query] = dataset.queries
        self.titles = {d.id: d.title for d in dataset.corpus if d.title}
        self.chunks = chunk_corpus(config.chunker, dataset)
        self._specs = {r.name: r for r in config.retrievers}
        self._gen_specs = {g.name: g for g in config.generators}
        self._generator_factory = generator_factory
        self._chat_factory = chat_factory
        self._retrievers: dict[str, Retriever] = {}
        self._generators: dict[str, Generator] = {}
        self._chats: dict[str, ChatModel] = {}

    @classmethod
    def from_yaml(cls, path: Path, **kwargs: Any) -> DemoSession:
        """A session for the experiment config at ``path``."""
        return cls(ExperimentConfig.from_yaml(path), **kwargs)

    @property
    def retriever_names(self) -> list[str]:
        """Retrievers in config order."""
        return list(self._specs)

    @property
    def generator_names(self) -> list[str]:
        """Generators in config order."""
        return list(self._gen_specs)

    def retriever(self, name: str) -> Retriever:
        """The retriever ``name``, built (with the components it fuses or reranks) once."""
        if name in self._retrievers:
            return self._retrievers[name]
        spec = self._specs[name]
        if isinstance(spec, HybridConfig):
            deps = spec.components
        elif isinstance(spec, RerankConfig):
            deps = [spec.component]
        else:
            deps = []
        for dep in deps:
            self.retriever(dep)
        cache = self.config.cache_dir / "embeddings" if self.config.cache_dir else None
        built = build_retriever(spec, self.chunks, self._retrievers, cache)
        self._retrievers[name] = built
        return built

    def _generator(self, name: str) -> Generator:
        if name not in self._generators:
            self._generators[name] = self._generator_factory(self._gen_specs[name])
        return self._generators[name]

    def _chat(self, name: str) -> ChatModel:
        if name not in self._chats:
            self._chats[name] = self._chat_factory(self._gen_specs[name])
        return self._chats[name]

    def find_query(self, text: str) -> Query | None:
        """The dataset query with exactly this text (ignoring outer whitespace), if any."""
        text = text.strip()
        return next((q for q in self.queries if q.text.strip() == text), None)

    def ask(
        self,
        query: str,
        retriever: str,
        generator: str,
        agent: AgentConfig | None = None,
        verify: bool = True,
        on_unsupported: RepairMode = "drop",
    ) -> DemoResult:
        """Answer ``query`` in plain mode, or in agent mode when ``agent`` is given.

        The question sent to the generator is ``query`` in the config's question
        template; the first search is ``query`` itself. ``verify`` and
        ``on_unsupported`` apply to plain mode (by default rejected citations are
        removed from the answer, the most useful repair mode in the benchmark); in
        agent mode ``agent`` decides. When ``query`` is a dataset
        query, every passage carries the qrels grade of its document.
        """
        query = " ".join(query.split())
        if not query:
            raise ValueError("empty question")
        k = self.config.top_k
        if agent is None:
            cfg = AgentConfig(
                decompose=False,
                max_rounds=1,
                k=k,
                max_contexts=k,
                verify=verify,
                on_unsupported=on_unsupported,
            )
        else:
            cfg = agent
        uses_chat = cfg.decompose or cfg.max_rounds > 1 or cfg.verify
        chat = self._chat(generator) if uses_chat else _NoChat()
        loop = Agent(self.retriever(retriever), self._generator(generator), chat, cfg)
        question = self.config.question(query)
        result = loop.run(question, query=query)

        answer = result.answer
        by_id = {c.id: c for c in self.chunks}
        contexts = [by_id[cid] for cid in answer.context_ids]
        cited, _ = parse_citations(answer.text, len(contexts))
        rejected = {c.passage for c in result.citation_checks if c.supported is False}
        checked = {c.passage for c in result.citation_checks if c.supported is not None}
        gold = self.find_query(query)
        passages = [
            Passage(
                number=i,
                chunk=chunk,
                title=self.titles.get(chunk.doc_id),
                cited=i in cited,
                relevance=gold.relevant_doc_ids.get(chunk.doc_id, 0) if gold else None,
                supported=False if i in rejected else (True if i in checked else None),
            )
            for i, chunk in enumerate(contexts, start=1)
        ]
        return DemoResult(
            question=question,
            query=query,
            mode="plain" if agent is None else "agent",
            retriever=retriever,
            generator=generator,
            answer=answer,
            passages=passages,
            checks=result.citation_checks,
            trace=result.trace,
            draft=result.draft,
        )


class _NoChat:
    """Stands in for the chat model when the agent is configured to make no chat call."""

    @property
    def name(self) -> str:
        return "none"

    def complete(self, messages: list[dict[str, str]]) -> ChatReply:
        raise RuntimeError("this agent configuration should make no chat call")
