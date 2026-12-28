"""Run a RAG experiment described by an :class:`ExperimentConfig` and write a report.

Every retriever searches the queries once; each pipeline then hands the top
``top_k`` chunks of its retriever to its generator, and the judge (if any)
scores every answer. A pipeline with an ``agent`` section instead runs the
agent loop (:mod:`rag_lab.agent`) over its retriever, and the judge sees the
passages the agent answered from. Answers, agent runs and judgements are cached
on disk by the content of the request, so an interrupted run resumes where it
stopped and adding a pipeline only pays for the new one.

Output goes to ``<output_dir>/<name>-<config hash>/``:

- ``results.json``: config, hash, dataset stats and one summary per pipeline;
- ``results.md``: the summaries as a markdown table;
- ``answers.jsonl``: one record per pipeline and query with the retrieved
  documents, the answer and its judgement;
- ``traces.jsonl`` (agent pipelines only): the full trace and citation checks
  of every agent run.
"""

from __future__ import annotations

import json
import statistics
import sys
import threading
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from rag_lab.agent import Agent, AgentResult, ChatModel, OpenAICompatibleChat
from rag_lab.datasets import load_dataset
from rag_lab.env import MissingAPIKeyError
from rag_lab.eval.answers import DEFAULT_JUDGE_PROMPT_VERSION, Judgement, LLMJudge
from rag_lab.eval.config import HybridConfig, RerankConfig
from rag_lab.eval.retrieval import evaluate_retrieval
from rag_lab.eval.runner import build_retriever, chunk_corpus
from rag_lab.eval.significance import PairedComparison, compare_scores
from rag_lab.experiment.cache import JsonCache, cache_key
from rag_lab.experiment.config import (
    ExperimentConfig,
    GeneratorConfig,
    JudgeConfig,
    PipelineConfig,
)
from rag_lab.generate import Answer, Generator, get_generator
from rag_lab.generate.prompt import DEFAULT_PROMPT_VERSION, is_abstention
from rag_lab.index import DenseRetriever, Retriever
from rag_lab.models import Chunk, RetrievedChunk


class Judge(Protocol):
    """Anything that scores an answer against the chunks it was generated from."""

    @property
    def name(self) -> str:
        """Stable identifier of the judge."""
        ...

    def judge(self, answer: Answer, contexts: Sequence[Chunk]) -> Judgement:
        """Score ``answer``; ``contexts`` are the chunks shown to the generator."""
        ...


GeneratorFactory = Callable[[GeneratorConfig], Generator]
JudgeFactory = Callable[[JudgeConfig], Judge]
ChatFactory = Callable[[GeneratorConfig], ChatModel]


def default_chat_factory(spec: GeneratorConfig) -> ChatModel:
    """The agent's planning model: the generator's model on the same endpoint, JSON mode."""
    return OpenAICompatibleChat(spec.model, provider=spec.provider, base_url=spec.base_url)


class LockedRetriever:
    """Serialises searches of a shared retriever across the agent's worker threads.

    The plain pipelines search all queries up front; agent pipelines search new
    queries while answering, and embedders and rerankers are not thread-safe.
    """

    def __init__(self, retriever: Retriever) -> None:
        """Wrap ``retriever``."""
        self.retriever = retriever
        self._lock = threading.Lock()

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        """Search under the lock."""
        with self._lock:
            return self.retriever.search(query, k)


def default_generator_factory(spec: GeneratorConfig) -> Generator:
    """Build an OpenAI-compatible generator from its config."""
    params = dict(spec.params)
    if spec.base_url is not None:
        params["base_url"] = spec.base_url
    return get_generator(spec.provider, spec.model, **params)


def default_judge_factory(spec: JudgeConfig) -> Judge:
    """Build an :class:`LLMJudge` from its config."""
    return LLMJudge(model=spec.model, provider=spec.provider, base_url=spec.base_url, **spec.params)


@dataclass
class Record:
    """One query answered by one pipeline."""

    pipeline: str
    query_id: str
    question: str
    retrieved_doc_ids: list[str]
    answer: Answer
    judgement: Judgement | None = None
    agent: AgentResult | None = field(default=None, repr=False)

    @property
    def llm_calls(self) -> int:
        """Model calls spent on this query (the judge excluded)."""
        return self.agent.trace.llm_calls if self.agent else 1

    @property
    def searches(self) -> int:
        """Retriever calls spent on this query."""
        return self.agent.trace.searches if self.agent else 1

    @property
    def tokens(self) -> int:
        """Prompt plus completion tokens of every model call (the judge excluded)."""
        if self.agent:
            return self.agent.trace.prompt_tokens + self.agent.trace.completion_tokens
        return (self.answer.prompt_tokens or 0) + (self.answer.completion_tokens or 0)

    @property
    def latency_s(self) -> float:
        """Time to answer: the answer call, or every agent step including retrieval."""
        return self.agent.trace.latency_s if self.agent else self.answer.latency_s

    def to_json(self) -> dict[str, Any]:
        """A JSON-serialisable dict; agent runs add a summary (full traces are separate)."""
        out: dict[str, Any] = {
            "pipeline": self.pipeline,
            "query_id": self.query_id,
            "question": self.question,
            "retrieved_doc_ids": self.retrieved_doc_ids,
            "answer": self.answer.model_dump(mode="json"),
            "judgement": self.judgement.model_dump(mode="json") if self.judgement else None,
        }
        if self.agent is not None:
            trace = self.agent.trace
            out["agent"] = {
                "stop_reason": trace.stop_reason,
                "searches": trace.searches,
                "llm_calls": trace.llm_calls,
                "tokens": self.tokens,
                "latency_s": trace.latency_s,
                "supported_citation_rate": self.agent.supported_citation_rate,
                "step_errors": sum(s.error is not None for s in trace.steps),
            }
        return out


@dataclass
class PipelineSummary:
    """Retrieval, answer and judge statistics of one pipeline."""

    name: str
    retriever: str
    generator: str
    retrieval: dict[str, float]
    answers: dict[str, float | int | None]
    judge: dict[str, float | int | None] | None = None
    cost: dict[str, float | int | None] = field(default_factory=dict)
    agent: dict[str, Any] | None = None


@dataclass
class ExperimentReport:
    """Everything an experiment run produced."""

    config: ExperimentConfig
    dataset_stats: dict[str, int | float]
    num_chunks: int
    summaries: list[PipelineSummary]
    records: list[Record] = field(repr=False)
    skipped: dict[str, str] = field(default_factory=dict)
    comparisons: list[PairedComparison] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        """A JSON-serialisable summary (per-query records excluded)."""
        return {
            "config": self.config.model_dump(mode="json"),
            "config_hash": self.config.config_hash(),
            "question_template": self.config.template,
            "dataset_stats": self.dataset_stats,
            "num_chunks": self.num_chunks,
            "pipelines": [
                {
                    "name": s.name,
                    "retriever": s.retriever,
                    "generator": s.generator,
                    "retrieval": s.retrieval,
                    "answers": s.answers,
                    "judge": s.judge,
                    "cost": s.cost,
                    "agent": s.agent,
                }
                for s in self.summaries
            ],
            "skipped": self.skipped,
            "significance": [c.to_json() for c in self.comparisons],
        }

    def to_markdown(self) -> str:
        """The pipeline summaries as a markdown table."""
        cfg, k = self.config, self.config.top_k
        judged = cfg.judge is not None and any(s.judge for s in self.summaries)
        head = [
            "pipeline",
            f"nDCG@{k}",
            f"recall@{k}",
            "abstained",
            "cited",
            "invalid cites",
            "LLM calls",
            "tokens",
            "latency s",
        ]
        if judged:
            head += ["faithfulness", "relevance", "relevance (answered)"]
        lines = [
            f"# {cfg.name}",
            "",
            f"Dataset `{cfg.dataset.name}` ({cfg.dataset.split}): "
            f"{self.dataset_stats['queries']} queries, {self.dataset_stats['documents']} "
            f"documents, {self.num_chunks} chunks; top {k} chunks per answer; "
            f"config hash `{cfg.config_hash()}`.",
            "",
            f"Question template: `{cfg.template}`.",
            "",
            "| " + " | ".join(head) + " |",
            "|---|" + "---:|" * (len(head) - 1),
        ]
        for s in self.summaries:
            a = s.answers
            cells = [
                s.name,
                _fmt(s.retrieval[f"ndcg@{k}"]),
                _fmt(s.retrieval[f"recall@{k}"]),
                _pct(a["abstention_rate"]),
                _pct(a["cited_rate"]),
                str(a["invalid_citations"]),
                _fmt(s.cost.get("mean_llm_calls"), 1),
                _fmt(s.cost.get("mean_tokens"), 0),
                _fmt(s.cost.get("mean_latency_s"), 2),
            ]
            if judged:
                j = s.judge or {}
                cells += [
                    _fmt(j.get("faithfulness")),
                    _fmt(j.get("relevance")),
                    _fmt(j.get("relevance_answered")),
                ]
            lines.append("| " + " | ".join(cells) + " |")
        lines += [
            "",
            "abstained: share of answers that are the prompt's fixed 'I don't know'; cited: share "
            "of the other answers with at least one valid citation; relevance (answered): judge "
            "relevance over non-abstained answers only. LLM calls, tokens and latency are means "
            "per query without the judge; an agent's latency sums all its steps.",
        ]
        agents = [s for s in self.summaries if s.agent is not None]
        if agents:
            lines += [
                "",
                "| agent pipeline | searches | supported citations | step errors | stop reasons |",
                "|---|---:|---:|---:|---|",
            ]
            for s in agents:
                ag = s.agent or {}
                stops = ", ".join(f"{k} {v}" for k, v in ag["stop_reasons"].items())
                lines.append(
                    f"| {s.name} | {_fmt(s.cost.get('mean_searches'), 1)} | "
                    f"{_fmt(ag['supported_citation_rate'], 2)} | {ag['step_errors']} | {stops} |"
                )
            lines.append(
                "supported citations: share of checked (sentence, passage) citations the "
                "agent's verifier found supported."
            )
        if judged and cfg.judge is not None:
            lines.append(f"Judge: `{cfg.judge.provider}/{cfg.judge.model}`.")
        for name, reason in self.skipped.items():
            lines.append(f"Skipped `{name}`: {reason}.")
        if self.comparisons:
            lines += ["", *answer_comparisons_markdown(self.comparisons)]
        return "\n".join(lines) + "\n"


def answer_comparisons_markdown(comparisons: Sequence[PairedComparison]) -> list[str]:
    """Markdown lines for paired answer-metric comparisons against one baseline."""
    if not comparisons:
        return []
    lines = [
        f"Paired tests against `{comparisons[0].baseline}`: delta = pipeline - baseline over "
        "the queries scored for both, 95% bootstrap CI, two-sided randomization p.",
        "",
        "| pipeline | metric | queries | pipeline mean | delta | 95% CI | p |",
        "|---|---|---:|---:|---:|---|---:|",
    ]
    for c in comparisons:
        p = "< 0.001" if c.p_value < 0.001 else f"{c.p_value:.3f}"
        lines.append(
            f"| {c.system} | {c.metric} | {c.queries} | {c.system_mean:.3f} | {c.delta:+.3f} | "
            f"[{c.ci_low:+.3f}, {c.ci_high:+.3f}] | {p} |"
        )
    return lines


def per_query_answer_scores(
    records: Sequence[Record], metric: str
) -> dict[str, dict[str, float | None]]:
    """``pipeline -> query id -> score`` for ``faithfulness``, ``relevance`` or ``answered``."""
    out: dict[str, dict[str, float | None]] = {}
    for r in records:
        score: float | None
        if metric == "answered":
            score = 0.0 if r.answer.abstained else 1.0
        elif r.judgement is None:
            score = None
        else:
            score = getattr(r.judgement, metric)
        out.setdefault(r.pipeline, {})[r.query_id] = score
    return out


def _fmt(value: float | int | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _pct(value: float | int | None) -> str:
    return "-" if value is None else f"{100 * value:.0f}%"


def summarize_answers(answers: Sequence[Answer]) -> dict[str, float | int | None]:
    """Abstention and citation rates, latency and token totals of a list of answers."""
    n = len(answers)
    answered = [a for a in answers if not a.abstained]
    return {
        "answers": n,
        "abstention_rate": (n - len(answered)) / n if n else None,
        "cited_rate": (sum(bool(a.cited_ids) for a in answered) / len(answered))
        if answered
        else None,
        "invalid_citations": sum(len(a.invalid_citations) for a in answers),
        "mean_latency_s": statistics.fmean(a.latency_s for a in answers) if n else None,
        "prompt_tokens": sum(a.prompt_tokens or 0 for a in answers),
        "completion_tokens": sum(a.completion_tokens or 0 for a in answers),
        "truncated": sum(a.finish_reason == "length" for a in answers),
    }


def summarize_judgements(
    answers: Sequence[Answer], judgements: Sequence[Judgement]
) -> dict[str, float | int | None]:
    """Mean faithfulness and relevance, plus relevance over non-abstained answers."""
    faith = [j.faithfulness for j in judgements if j.faithfulness is not None]
    rel = [j.relevance for j in judgements if j.relevance is not None]
    rel_answered = [
        j.relevance
        for a, j in zip(answers, judgements, strict=True)
        if not a.abstained and j.relevance is not None
    ]
    return {
        "faithfulness": statistics.fmean(faith) if faith else None,
        "faithfulness_n": len(faith),
        "relevance": statistics.fmean(rel) if rel else None,
        "relevance_n": len(rel),
        "relevance_answered": statistics.fmean(rel_answered) if rel_answered else None,
        "relevance_answered_n": len(rel_answered),
        "judge_errors": sum(len(j.errors) for j in judgements),
        "judge_prompt_tokens": sum(j.prompt_tokens for j in judgements),
        "judge_completion_tokens": sum(j.completion_tokens for j in judgements),
    }


def summarize_cost(records: Sequence[Record]) -> dict[str, float | int | None]:
    """Mean model calls, searches, tokens and latency per query (the judge excluded)."""
    if not records:
        return {"mean_llm_calls": None, "mean_searches": None, "mean_tokens": None}
    latencies = [r.latency_s for r in records]
    return {
        "mean_llm_calls": statistics.fmean(r.llm_calls for r in records),
        "mean_searches": statistics.fmean(r.searches for r in records),
        "mean_tokens": statistics.fmean(r.tokens for r in records),
        "total_tokens": sum(r.tokens for r in records),
        "mean_latency_s": statistics.fmean(latencies),
        "median_latency_s": statistics.median(latencies),
    }


def summarize_agent(results: Sequence[AgentResult]) -> dict[str, Any]:
    """Stop reasons, verified citation support and unusable model replies of agent runs."""
    verdicts = [c.supported for r in results for c in r.citation_checks if c.supported is not None]
    return {
        "stop_reasons": dict(Counter(r.trace.stop_reason or "none" for r in results)),
        "supported_citation_rate": sum(verdicts) / len(verdicts) if verdicts else None,
        "checked_citations": len(verdicts),
        "step_errors": sum(s.error is not None for r in results for s in r.trace.steps),
    }


def rederive_abstention(answer: Answer) -> Answer:
    """``answer`` with ``abstained`` recomputed from its text by the current detector.

    Cached answers keep the flag of the detector that was current when they were
    generated; recomputing it keeps old caches consistent with fresh answers.
    """
    abstained = is_abstention(answer.text)
    if abstained == answer.abstained:
        return answer
    return answer.model_copy(update={"abstained": abstained})


def _contexts_key(contexts: Sequence[Chunk]) -> list[list[str]]:
    return [[c.id, c.text] for c in contexts]


def _answer_key(spec: GeneratorConfig, question: str, contexts: Sequence[Chunk]) -> str:
    params = {"prompt_version": DEFAULT_PROMPT_VERSION, **spec.params}
    return cache_key(
        {
            "generator": {"provider": spec.provider, "model": spec.model, "params": params},
            "question": question,
            "contexts": _contexts_key(contexts),
        }
    )


def _retriever_lineage(config: ExperimentConfig, name: str) -> list[dict[str, Any]]:
    """The config of retriever ``name`` and of every retriever it is built from."""
    specs = {r.name: r for r in config.retrievers}
    out: list[dict[str, Any]] = []
    pending = [name]
    while pending:
        spec = specs[pending.pop()]
        out.append(spec.model_dump(mode="json"))
        if isinstance(spec, HybridConfig):
            pending += spec.components
        elif isinstance(spec, RerankConfig):
            pending.append(spec.component)
    return out


def _agent_key(
    config: ExperimentConfig,
    pipe: PipelineConfig,
    gen_spec: GeneratorConfig,
    chat_spec: GeneratorConfig,
    question: str,
    query: str,
) -> str:
    """Everything an agent run depends on: corpus, chunking, retriever, models and loop."""
    ds = config.dataset
    corpus: dict[str, Any] = {"name": ds.name, "split": ds.split, "corpus_limit": ds.corpus_limit}
    if ds.corpus_limit is not None:  # the kept documents depend on the queries
        corpus["limit"] = ds.limit
    assert pipe.agent is not None
    return cache_key(
        {
            "corpus": corpus,
            "chunker": config.chunker.model_dump(mode="json") if config.chunker else None,
            "retriever": _retriever_lineage(config, pipe.retriever),
            "generator": {
                "provider": gen_spec.provider,
                "model": gen_spec.model,
                "params": {"prompt_version": DEFAULT_PROMPT_VERSION, **gen_spec.params},
            },
            "chat": {"provider": chat_spec.provider, "model": chat_spec.model},
            "agent": pipe.agent.model_dump(mode="json"),
            "question": question,
            "query": query,
        }
    )


def _judge_params(spec: JudgeConfig) -> dict[str, Any]:
    """The judge params with the effective prompt version, as used in the cache key.

    The version is always resolved, so a change of the default never serves a
    judgement made with another prompt. ``v1`` judgements were cached before the
    version was part of the key, so ``v1`` keeps the old, version-free form.
    """
    params = dict(spec.params)
    version = params.pop("prompt_version", DEFAULT_JUDGE_PROMPT_VERSION)
    if version != "v1":
        params["prompt_version"] = version
    return params


def _judge_key(spec: JudgeConfig, answer: Answer, contexts: Sequence[Chunk]) -> str:
    judge = {"provider": spec.provider, "model": spec.model, "params": _judge_params(spec)}
    return cache_key(
        {
            "judge": judge,
            "question": answer.question,
            "answer": answer.text,
            "contexts": _contexts_key(contexts),
        }
    )


def run_experiment(
    config: ExperimentConfig,
    generator_factory: GeneratorFactory = default_generator_factory,
    judge_factory: JudgeFactory = default_judge_factory,
    log: Callable[[str], None] | None = None,
    chat_factory: ChatFactory = default_chat_factory,
) -> ExperimentReport:
    """Retrieve, generate and judge for every pipeline; see the module docstring."""
    say = log or (lambda msg: print(msg, file=sys.stderr))
    ds_cfg = config.dataset
    dataset = load_dataset(
        ds_cfg.name, split=ds_cfg.split, limit=ds_cfg.limit, corpus_limit=ds_cfg.corpus_limit
    )
    chunks = chunk_corpus(config.chunker, dataset)
    cache = JsonCache(config.cache_dir)
    embed_cache = config.cache_dir / "embeddings" if config.cache_dir else None
    queries = dataset.queries
    query_texts = [q.text for q in queries]
    pipelines = config.resolved_pipelines
    used = {p.retriever for p in pipelines if p.agent is None}  # agents search as they go

    # retrieval: build every retriever (later ones may depend on earlier ones), search used ones
    built: dict[str, Retriever] = {}
    hits: dict[str, dict[str, list[Chunk]]] = {}
    for spec in config.retrievers:
        retriever = build_retriever(spec, chunks, built, embed_cache)
        if isinstance(retriever, DenseRetriever):
            retriever.prepare(query_texts)
        built[spec.name] = retriever
        if spec.name in used:
            say(f"retrieving with {spec.name}")
            hits[spec.name] = {
                q.id: [h.chunk for h in retriever.search(q.text, config.top_k)] for q in queries
            }

    skipped: dict[str, str] = {}
    generators: dict[str, Generator] = {}
    for gen_spec in config.generators:
        try:
            generators[gen_spec.name] = generator_factory(gen_spec)
        except MissingAPIKeyError as exc:
            skipped[gen_spec.name] = str(exc)
    judge: Judge | None = None
    if config.judge is not None:
        try:
            judge = judge_factory(config.judge)
        except MissingAPIKeyError as exc:
            skipped["judge"] = str(exc)
    gen_specs = {g.name: g for g in config.generators}

    def generate(spec: GeneratorConfig, gen: Generator, question: str, ctx: list[Chunk]) -> Answer:
        key = _answer_key(spec, question, ctx)
        cached = cache.get("answers", key)
        if cached is not None:
            return rederive_abstention(Answer.model_validate(cached))
        answer = gen.generate(question, ctx)
        cache.put("answers", key, answer.model_dump(mode="json"))
        return answer

    def score(answer: Answer, ctx: list[Chunk]) -> Judgement | None:
        if judge is None or config.judge is None:
            return None
        key = _judge_key(config.judge, answer, ctx)
        cached = cache.get("judgements", key)
        if cached is not None:
            return Judgement.model_validate(cached)
        judgement = judge.judge(answer, ctx)
        if not judgement.errors:  # retry malformed replies on the next run
            cache.put("judgements", key, judgement.model_dump(mode="json"))
        return judgement

    def run_one(
        pipe: PipelineConfig,
        gen_spec: GeneratorConfig,
        gen: Generator,
        pipe_hits: dict[str, list[Chunk]],
        query_id: str,
        query_text: str,
    ) -> Record:
        ctx = pipe_hits[query_id]
        question = config.question(query_text)
        answer = generate(gen_spec, gen, question, ctx)
        return Record(
            pipeline=pipe.name,
            query_id=query_id,
            question=question,
            retrieved_doc_ids=ranked_doc_ids_from_chunks(ctx),
            answer=answer,
            judgement=score(answer, ctx),
        )

    def run_agent_one(pipe: PipelineConfig, agent: Agent, query_id: str, query_text: str) -> Record:
        question = config.question(query_text)
        key = _agent_key(
            config,
            pipe,
            gen_specs[pipe.generator],
            gen_specs[pipe.chat_generator],
            question,
            query_text,
        )
        cached = cache.get("agent", key)
        if cached is not None:
            result = AgentResult.model_validate(cached)
            result.answer = rederive_abstention(result.answer)
        else:
            result = agent.run(question, query=query_text)
            cache.put("agent", key, result.model_dump(mode="json"))
        ctx = [chunk_by_id[cid] for cid in result.answer.context_ids]
        return Record(
            pipeline=pipe.name,
            query_id=query_id,
            question=question,
            retrieved_doc_ids=ranked_doc_ids_from_chunks(ctx),
            answer=result.answer,
            judgement=score(result.answer, ctx),
            agent=result,
        )

    chunk_by_id = {c.id: c for c in chunks}
    chats: dict[str, ChatModel] = {}
    summaries: list[PipelineSummary] = []
    records: list[Record] = []
    for pipe in pipelines:
        if pipe.generator not in generators:
            continue
        task: Callable[[str, str], Record]
        if pipe.agent is not None:
            chat_name = pipe.chat_generator
            if chat_name not in chats:
                try:
                    chats[chat_name] = chat_factory(gen_specs[chat_name])
                except MissingAPIKeyError as exc:
                    skipped[pipe.name] = str(exc)
                    continue
            agent = Agent(
                LockedRetriever(built[pipe.retriever]),
                generators[pipe.generator],
                chats[chat_name],
                pipe.agent,
            )
            task = partial(run_agent_one, pipe, agent)
        else:
            task = partial(
                run_one,
                pipe,
                gen_specs[pipe.generator],
                generators[pipe.generator],
                hits[pipe.retriever],
            )
        say(f"running {pipe.name} on {len(queries)} queries")
        with ThreadPoolExecutor(max_workers=config.workers) as pool:
            pipe_records = list(pool.map(task, [q.id for q in queries], query_texts))
        records += pipe_records
        agent_results = [r.agent for r in pipe_records if r.agent is not None]

        rankings = {r.query_id: r.retrieved_doc_ids for r in pipe_records}
        answers = [r.answer for r in pipe_records]
        judgements = [r.judgement for r in pipe_records if r.judgement is not None]
        summaries.append(
            PipelineSummary(
                name=pipe.name,
                retriever=pipe.retriever,
                generator=pipe.generator,
                retrieval=evaluate_retrieval(rankings, dataset.qrels, ks=[config.top_k]),
                answers=summarize_answers(answers),
                judge=summarize_judgements(answers, judgements) if judge is not None else None,
                cost=summarize_cost(pipe_records),
                agent=summarize_agent(agent_results) if pipe.agent is not None else None,
            )
        )
    comparisons: list[PairedComparison] = []
    sig = config.significance
    if sig is not None and any(s.name == sig.baseline for s in summaries):
        for metric in sig.metrics:
            comparisons += compare_scores(
                per_query_answer_scores(records, metric),
                sig.baseline,
                metric,
                resamples=sig.resamples,
                seed=sig.seed,
            )
    return ExperimentReport(
        config=config,
        dataset_stats=dataset.stats(),
        num_chunks=len(chunks),
        summaries=summaries,
        records=records,
        skipped=skipped,
        comparisons=comparisons,
    )


def ranked_doc_ids_from_chunks(chunks: Sequence[Chunk]) -> list[str]:
    """Document ids of ranked chunks, first occurrence of each document only."""
    return list(dict.fromkeys(c.doc_id for c in chunks))


def run_directory(config: ExperimentConfig) -> Path:
    """Where the run of ``config`` is written: ``<output_dir>/<name>-<config hash>``."""
    return config.output_dir / f"{config.name}-{config.config_hash()}"


def write_report(report: ExperimentReport) -> Path:
    """Write ``results.json``, ``results.md`` and ``answers.jsonl``; return the run directory."""
    directory = run_directory(report.config)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "results.json").write_text(
        json.dumps(report.to_json(), indent=2) + "\n", encoding="utf-8"
    )
    (directory / "results.md").write_text(report.to_markdown(), encoding="utf-8")
    with (directory / "answers.jsonl").open("w", encoding="utf-8") as fh:
        for record in report.records:
            fh.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")
    agent_records = [r for r in report.records if r.agent is not None]
    if agent_records:
        with (directory / "traces.jsonl").open("w", encoding="utf-8") as fh:
            for r in agent_records:
                assert r.agent is not None
                row = {
                    "pipeline": r.pipeline,
                    "query_id": r.query_id,
                    "trace": r.agent.trace.model_dump(mode="json"),
                    "citation_checks": [c.model_dump(mode="json") for c in r.agent.citation_checks],
                }
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return directory
