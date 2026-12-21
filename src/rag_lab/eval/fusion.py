"""Offline tuning of reciprocal rank fusion over saved document rankings.

``rag-lab eval retrieval`` saves every retriever's ranking per query in
``rankings.json``. Fusing those lists again is cheap, so RRF weights and
``rrf_k`` can be swept on a development split without re-running any model,
then copied into a config and evaluated once on the test split.

On a chunked corpus a :class:`~rag_lab.index.HybridRetriever` fuses chunk rankings
and only then collapses them to documents, which is not the same as fusing the
document rankings. Chunked runs therefore also save ``chunk_rankings.json``, and
:func:`tune_from_run` fuses those so the sweep reproduces the hybrid exactly (when
the hybrid's ``candidates`` does not exceed the run's depth).
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from rag_lab.eval.retrieval import Qrels, evaluate_retrieval
from rag_lab.eval.runner import load_run, make_chunks
from rag_lab.eval.significance import parse_metric

Rankings = Mapping[str, Sequence[str]]
"""query id -> ranked document ids."""


def fuse_doc_rankings(
    rankings: Sequence[Sequence[str]], weights: Sequence[float], rrf_k: int = 60
) -> list[str]:
    """RRF over document-id lists: ``score(d) = sum_i w_i / (rrf_k + rank_i(d))``.

    Matches :func:`rag_lab.index.reciprocal_rank_fusion` (ranks start at 1, ties
    break by first appearance across the lists) but works on plain ids.
    """
    if len(weights) != len(rankings):
        raise ValueError(f"{len(rankings)} rankings but {len(weights)} weights")
    if rrf_k < 0:
        raise ValueError("rrf_k must be >= 0")
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, weights, strict=True):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + weight / (rrf_k + rank)
    first_seen = {doc_id: i for i, doc_id in enumerate(scores)}
    return sorted(scores, key=lambda d: (-scores[d], first_seen[d]))


def fuse_chunk_rankings(
    rankings: Sequence[Sequence[str]],
    weights: Sequence[float],
    rrf_k: int,
    chunk_doc: Mapping[str, str],
    depth: int,
) -> list[str]:
    """RRF over chunk-id lists, keep the top ``depth`` chunks, then rank their documents.

    This is what a ``HybridRetriever`` searched for ``depth`` hits followed by
    :func:`rag_lab.eval.retrieval.ranked_doc_ids` computes: a document's rank is
    the rank of its best fused chunk.
    """
    if depth < 1:
        raise ValueError("depth must be >= 1")
    seen: set[str] = set()
    docs: list[str] = []
    for chunk_id in fuse_doc_rankings(rankings, weights, rrf_k)[:depth]:
        doc_id = chunk_doc[chunk_id]
        if doc_id not in seen:
            seen.add(doc_id)
            docs.append(doc_id)
    return docs


@dataclass(frozen=True)
class FusionSetting:
    """One point of the sweep and the metrics it reached."""

    weights: tuple[float, ...]
    rrf_k: int
    metrics: dict[str, float]


def sweep_rrf(
    components: Sequence[Rankings],
    qrels: Mapping[str, Qrels],
    weight_grid: Sequence[Sequence[float]],
    rrf_ks: Sequence[int] = (60,),
    ks: Sequence[int] = (10, 100),
    chunk_doc: Mapping[str, str] | None = None,
    depth: int = 100,
) -> list[FusionSetting]:
    """Evaluate RRF for every combination of ``weight_grid`` x ``rrf_ks``.

    ``components`` are per-retriever rankings; ``weight_grid`` holds one weight
    vector per setting (one weight per component). Returns settings in grid order.
    With ``chunk_doc`` (chunk id -> document id) the rankings hold chunk ids and are
    fused with :func:`fuse_chunk_rankings` at ``depth``; otherwise they hold
    document ids and ``depth`` is unused.
    """
    if not components:
        raise ValueError("need at least one component ranking")
    query_ids = list(qrels)
    out: list[FusionSetting] = []
    for weights, rrf_k in itertools.product(weight_grid, rrf_ks):
        lists = {qid: [c.get(qid, []) for c in components] for qid in query_ids}
        if chunk_doc is None:
            run = {qid: fuse_doc_rankings(ls, weights, rrf_k) for qid, ls in lists.items()}
        else:
            run = {
                qid: fuse_chunk_rankings(ls, weights, rrf_k, chunk_doc, depth)
                for qid, ls in lists.items()
            }
        metrics = evaluate_retrieval(run, qrels, ks=ks)
        out.append(FusionSetting(tuple(float(w) for w in weights), rrf_k, metrics))
    return out


def best_setting(settings: Sequence[FusionSetting], metric: str) -> FusionSetting:
    """The setting with the highest ``metric``; the first one wins ties."""
    if not settings:
        raise ValueError("no settings to choose from")
    return max(settings, key=lambda s: s.metrics[metric])


def tune_from_run(
    run_dir: Path,
    components: Sequence[str],
    metric: str = "ndcg@10",
    steps: int = 10,
    rrf_ks: Sequence[int] = (60,),
) -> tuple[list[FusionSetting], FusionSetting]:
    """Sweep RRF over the saved rankings of ``components`` in a ``rag-lab eval retrieval`` run.

    The dataset named in the run's config is reloaded for its qrels. The first
    component's weight is swept by :func:`sparse_weight_grid`; the others stay at 1.
    When the run saved chunk rankings for every component, chunks are fused (the
    corpus is re-chunked from the run's config to map chunks to documents).
    """
    _, cutoff = parse_metric(metric)
    run = load_run(run_dir)
    missing = [c for c in components if c not in run.rankings]
    if missing:
        raise KeyError(f"{missing} not in {run_dir}; available: {sorted(run.rankings)}")
    ks = sorted({*run.config.ks, cutoff})
    rest = [1.0] * (len(components) - 1)
    grid = [(w, *rest) for w, _ in sparse_weight_grid(steps)]
    qrels = run.dataset.qrels
    if all(c in run.chunk_rankings for c in components):
        chunk_doc = {c.id: c.doc_id for c in make_chunks(run.config, run.dataset)}
        lists = [run.chunk_rankings[c] for c in components]
        settings = sweep_rrf(lists, qrels, grid, rrf_ks, ks, chunk_doc, run.config.depth)
    else:
        settings = sweep_rrf([run.rankings[c] for c in components], qrels, grid, rrf_ks, ks)
    return settings, best_setting(settings, metric)


def sparse_weight_grid(steps: int = 10) -> list[tuple[float, float]]:
    """``(w_sparse, 1.0)`` for ``w_sparse`` in ``0, 1/steps, ..., 1``: dense weight fixed at 1."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    return [(round(i / steps, 4), 1.0) for i in range(steps + 1)]
