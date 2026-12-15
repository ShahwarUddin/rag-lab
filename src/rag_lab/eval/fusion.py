"""Offline tuning of reciprocal rank fusion over saved document rankings.

``rag-lab eval retrieval`` saves every retriever's ranking per query in
``rankings.json``. Fusing those lists again is cheap, so RRF weights and
``rrf_k`` can be swept on a development split without re-running any model,
then copied into a config and evaluated once on the test split.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from rag_lab.datasets import load_dataset
from rag_lab.eval.config import RetrievalEvalConfig
from rag_lab.eval.retrieval import Qrels, evaluate_retrieval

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
) -> list[FusionSetting]:
    """Evaluate RRF for every combination of ``weight_grid`` x ``rrf_ks``.

    ``components`` are per-retriever rankings; ``weight_grid`` holds one weight
    vector per setting (one weight per component). Returns settings in grid order.
    """
    if not components:
        raise ValueError("need at least one component ranking")
    query_ids = list(qrels)
    out: list[FusionSetting] = []
    for weights, rrf_k in itertools.product(weight_grid, rrf_ks):
        run = {
            qid: fuse_doc_rankings([c.get(qid, []) for c in components], weights, rrf_k)
            for qid in query_ids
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
    """
    name, _, cutoff = metric.partition("@")
    if name not in ("ndcg", "recall", "mrr") or not cutoff.isdigit() or int(cutoff) < 1:
        raise ValueError(f"metric must look like 'ndcg@10', got {metric!r}")
    config = RetrievalEvalConfig.model_validate(
        json.loads((run_dir / "results.json").read_text(encoding="utf-8"))["config"]
    )
    saved: dict[str, dict[str, list[str]]] = json.loads(
        (run_dir / "rankings.json").read_text(encoding="utf-8")
    )
    missing = [c for c in components if c not in saved]
    if missing:
        raise KeyError(f"{missing} not in {run_dir}; available: {sorted(saved)}")
    ds = config.dataset
    dataset = load_dataset(ds.name, split=ds.split, limit=ds.limit, corpus_limit=ds.corpus_limit)
    ks = sorted({*config.ks, int(cutoff)})
    rest = [1.0] * (len(components) - 1)
    grid = [(w, *rest) for w, _ in sparse_weight_grid(steps)]
    settings = sweep_rrf([saved[c] for c in components], dataset.qrels, grid, rrf_ks, ks)
    return settings, best_setting(settings, metric)


def sparse_weight_grid(steps: int = 10) -> list[tuple[float, float]]:
    """``(w_sparse, 1.0)`` for ``w_sparse`` in ``0, 1/steps, ..., 1``: dense weight fixed at 1."""
    if steps < 1:
        raise ValueError("steps must be >= 1")
    return [(round(i / steps, 4), 1.0) for i in range(steps + 1)]
