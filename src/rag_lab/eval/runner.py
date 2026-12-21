"""Run a retrieval benchmark described by a :class:`RetrievalEvalConfig` and write a report.

Output goes to ``<output_dir>/<timestamp>-<name>/``:

- ``results.json``: config, dataset stats, metrics and timings per retriever;
- ``results.md``: the same metrics as a markdown table, plus paired significance
  tests against a baseline when the config has a ``significance`` section;
- ``rankings.json``: per retriever, query id -> ranked document ids, so fusion
  weights or significance tests can be computed later without re-running models;
- ``chunk_rankings.json`` (chunked corpora only): per retriever, query id -> ranked
  chunk ids, because a hybrid fuses chunks, not documents, and offline fusion
  tuning must do the same to reproduce it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from rag_lab.chunking import chunk_documents, get_chunker
from rag_lab.datasets import RetrievalDataset, load_dataset
from rag_lab.embedding import get_embedder
from rag_lab.eval.config import (
    BM25Config,
    ChunkerConfig,
    DenseConfig,
    HybridConfig,
    RerankConfig,
    RetrievalEvalConfig,
)
from rag_lab.eval.retrieval import evaluate_retrieval, ranked_doc_ids
from rag_lab.eval.significance import PairedComparison, compare_runs
from rag_lab.index import BM25Index, DenseRetriever, HybridRetriever, Retriever
from rag_lab.models import Chunk
from rag_lab.rerank import RerankingRetriever, get_reranker


@dataclass
class RetrieverResult:
    """Metrics and timings of one retriever on one dataset."""

    name: str
    metrics: dict[str, float]
    build_seconds: float
    search_seconds: float
    rankings: dict[str, list[str]] = field(repr=False)
    chunk_rankings: dict[str, list[str]] | None = field(default=None, repr=False)


@dataclass
class RetrievalReport:
    """Everything a retrieval evaluation run produced."""

    config: RetrievalEvalConfig
    dataset_stats: dict[str, int | float]
    num_chunks: int
    results: list[RetrieverResult]
    comparisons: list[PairedComparison] = field(default_factory=list)

    def to_markdown(self, metric_names: list[str] | None = None) -> str:
        """Render the metrics as a markdown table, one row per retriever."""
        names = metric_names or _metric_columns(self.config.ks)
        ds = self.config.dataset
        lines = [
            f"# {self.config.name}",
            "",
            f"Dataset `{ds.name}` ({ds.split}): {self.dataset_stats['queries']} queries, "
            f"{self.dataset_stats['documents']} documents, {self.num_chunks} chunks.",
            "",
            "| retriever | " + " | ".join(names) + " | build s | search s |",
            "|---|" + "---:|" * (len(names) + 2),
        ]
        for r in self.results:
            cells = [f"{r.metrics[m]:.4f}" for m in names]
            lines.append(
                f"| {r.name} | " + " | ".join(cells) + f" | {r.build_seconds:.1f} | "
                f"{r.search_seconds:.1f} |"
            )
        if self.comparisons:
            lines += ["", *comparisons_markdown(self.comparisons)]
        return "\n".join(lines) + "\n"

    def to_json(self) -> dict[str, Any]:
        """A JSON-serialisable summary (rankings excluded)."""
        return {
            "config": self.config.model_dump(mode="json"),
            "dataset_stats": self.dataset_stats,
            "num_chunks": self.num_chunks,
            "results": [
                {
                    "name": r.name,
                    "metrics": r.metrics,
                    "build_seconds": round(r.build_seconds, 3),
                    "search_seconds": round(r.search_seconds, 3),
                }
                for r in self.results
            ],
            "significance": [c.to_json() for c in self.comparisons],
        }


def comparisons_markdown(comparisons: list[PairedComparison]) -> list[str]:
    """Markdown lines for paired comparisons that share a baseline and metric."""
    if not comparisons:
        return []
    first = comparisons[0]
    lines = [
        f"Paired tests against `{first.baseline}` on {first.metric} over {first.queries} "
        "queries: delta = system - baseline, 95% bootstrap CI, two-sided randomization p.",
        "",
        f"| retriever | {first.metric} | delta | 95% CI | p |",
        "|---|---:|---:|---|---:|",
        f"| {first.baseline} (baseline) | {first.baseline_mean:.4f} | | | |",
    ]
    for c in comparisons:
        lines.append(
            f"| {c.system} | {c.system_mean:.4f} | {c.delta:+.4f} | "
            f"[{c.ci_low:+.4f}, {c.ci_high:+.4f}] | {_format_p(c.p_value)} |"
        )
    return lines


def _format_p(p: float) -> str:
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def _metric_columns(ks: list[int]) -> list[str]:
    return [f"{m}@{k}" for m in ("ndcg", "recall", "mrr") for k in sorted(ks)]


def make_chunks(config: RetrievalEvalConfig, dataset: RetrievalDataset) -> list[Chunk]:
    """Chunk the corpus as ``config.chunker`` says; see :func:`chunk_corpus`."""
    return chunk_corpus(config.chunker, dataset)


def chunk_corpus(chunker_config: ChunkerConfig | None, dataset: RetrievalDataset) -> list[Chunk]:
    """Chunk the corpus, or index each document whole as ``"title text"`` without a chunker.

    Chunkers only see ``Document.text``. With ``prepend_title`` (the default) each
    chunk's text becomes ``"title chunk"`` so that chunked and whole-document runs
    see the same words; the chunk's ``start_char``/``end_char`` still refer to the
    document text.
    """
    if chunker_config is not None:
        chunker = get_chunker(chunker_config.name, **chunker_config.params)
        chunks = chunk_documents(chunker, dataset.corpus)
        if not chunker_config.prepend_title:
            return chunks
        titles = {d.id: d.title for d in dataset.corpus if d.title}
        return [
            c.model_copy(update={"text": f"{titles[c.doc_id]} {c.text}"})
            if c.doc_id in titles
            else c
            for c in chunks
        ]
    return [
        Chunk(id=d.id, doc_id=d.id, text=f"{d.title or ''} {d.text}".strip(), position=0)
        for d in dataset.corpus
    ]


def build_retriever(
    spec: BM25Config | DenseConfig | HybridConfig | RerankConfig,
    chunks: list[Chunk],
    built: dict[str, Retriever],
    cache_dir: Path | None,
) -> Retriever:
    """Build the retriever ``spec`` over ``chunks``; ``built`` holds earlier ones by name."""
    if isinstance(spec, BM25Config):
        return BM25Index(chunks, k1=spec.k1, b=spec.b)
    if isinstance(spec, DenseConfig):
        embedder = get_embedder(spec.embedder, cache_dir=cache_dir, **spec.params)
        return DenseRetriever.build(embedder, chunks)
    if isinstance(spec, RerankConfig):
        reranker = get_reranker(spec.reranker, **spec.params)
        return RerankingRetriever(built[spec.component], reranker, candidates=spec.candidates)
    return HybridRetriever(
        [built[c] for c in spec.components],
        weights=spec.weights,
        rrf_k=spec.rrf_k,
        candidates=spec.candidates,
    )


def run_retrieval_eval(config: RetrievalEvalConfig) -> RetrievalReport:
    """Load the dataset, build every retriever, search all queries and score the rankings."""
    ds_cfg = config.dataset
    dataset = load_dataset(
        ds_cfg.name, split=ds_cfg.split, limit=ds_cfg.limit, corpus_limit=ds_cfg.corpus_limit
    )
    chunks = make_chunks(config, dataset)
    query_texts = [q.text for q in dataset.queries]
    qrels = dataset.qrels

    built: dict[str, Retriever] = {}
    results: list[RetrieverResult] = []
    for spec in config.retrievers:
        start = time.perf_counter()
        retriever = build_retriever(spec, chunks, built, config.cache_dir)
        if isinstance(retriever, DenseRetriever):
            retriever.prepare(query_texts)
        build_seconds = time.perf_counter() - start
        built[spec.name] = retriever

        start = time.perf_counter()
        hits = {q.id: retriever.search(q.text, config.depth) for q in dataset.queries}
        search_seconds = time.perf_counter() - start
        rankings = {qid: ranked_doc_ids(h) for qid, h in hits.items()}
        chunk_rankings = None
        if config.chunker is not None:
            chunk_rankings = {qid: [r.chunk.id for r in h] for qid, h in hits.items()}
        metrics = evaluate_retrieval(rankings, qrels, ks=config.ks)
        results.append(
            RetrieverResult(
                spec.name, metrics, build_seconds, search_seconds, rankings, chunk_rankings
            )
        )

    comparisons: list[PairedComparison] = []
    if config.significance is not None:
        sig = config.significance
        comparisons = compare_runs(
            {r.name: r.rankings for r in results},
            qrels,
            baseline=sig.baseline,
            metric=sig.metric,
            resamples=sig.resamples,
            seed=sig.seed,
        )
    return RetrievalReport(
        config=config,
        dataset_stats=dataset.stats(),
        num_chunks=len(chunks),
        results=results,
        comparisons=comparisons,
    )


@dataclass
class SavedRun:
    """The config, rankings and dataset of a finished ``rag-lab eval retrieval`` run."""

    config: RetrievalEvalConfig
    rankings: dict[str, dict[str, list[str]]]
    dataset: RetrievalDataset
    chunk_rankings: dict[str, dict[str, list[str]]] = field(default_factory=dict)


def load_run(run_dir: Path) -> SavedRun:
    """Read ``results.json`` and the rankings, and reload the dataset named in the config.

    ``chunk_rankings`` stays empty for whole-document runs and for chunked runs
    written before chunk rankings were saved.
    """
    config = RetrievalEvalConfig.model_validate(
        json.loads((run_dir / "results.json").read_text(encoding="utf-8"))["config"]
    )
    rankings: dict[str, dict[str, list[str]]] = json.loads(
        (run_dir / "rankings.json").read_text(encoding="utf-8")
    )
    chunk_path = run_dir / "chunk_rankings.json"
    chunk_rankings: dict[str, dict[str, list[str]]] = (
        json.loads(chunk_path.read_text(encoding="utf-8")) if chunk_path.is_file() else {}
    )
    ds = config.dataset
    dataset = load_dataset(ds.name, split=ds.split, limit=ds.limit, corpus_limit=ds.corpus_limit)
    return SavedRun(config, rankings, dataset, chunk_rankings)


def write_report(report: RetrievalReport, now: datetime | None = None) -> Path:
    """Write ``results.json``, ``results.md`` and the rankings; return the run directory."""
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    directory = report.config.output_dir / f"{stamp}-{report.config.name}"
    directory.mkdir(parents=True, exist_ok=False)
    (directory / "results.json").write_text(
        json.dumps(report.to_json(), indent=2) + "\n", encoding="utf-8"
    )
    (directory / "results.md").write_text(report.to_markdown(), encoding="utf-8")
    rankings = {r.name: r.rankings for r in report.results}
    (directory / "rankings.json").write_text(json.dumps(rankings) + "\n", encoding="utf-8")
    chunk_rankings = {
        r.name: r.chunk_rankings for r in report.results if r.chunk_rankings is not None
    }
    if chunk_rankings:
        (directory / "chunk_rankings.json").write_text(
            json.dumps(chunk_rankings) + "\n", encoding="utf-8"
        )
    return directory
