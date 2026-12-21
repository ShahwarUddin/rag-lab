"""Paired significance tests over per-query retrieval scores.

Two retrievers evaluated on the same queries give paired scores. The tests here
treat the query as the unit of sampling (Smucker, Allan and Carterette, 2007):

- :func:`paired_randomization_test`: two-sided p-value for "the mean difference
  is zero", by randomly flipping the sign of each per-query difference;
- :func:`paired_bootstrap_ci`: percentile bootstrap confidence interval of the
  mean difference, resampling queries with replacement.

Both are seeded, so a report is reproducible. No correction for multiple
comparisons is applied; with many retrievers compared against one baseline,
read small p-values with that in mind.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from rag_lab.eval.retrieval import Qrels, mrr_at_k, ndcg_at_k, recall_at_k

_METRICS = {"ndcg": ndcg_at_k, "recall": recall_at_k, "mrr": mrr_at_k}
_BATCH = 1000


def parse_metric(metric: str) -> tuple[str, int]:
    """Split ``"ndcg@10"`` into ``("ndcg", 10)``; raise ``ValueError`` on anything else."""
    name, _, cutoff = metric.partition("@")
    if name not in _METRICS or not cutoff.isdigit() or int(cutoff) < 1:
        raise ValueError(f"metric must look like 'ndcg@10' or 'recall@100', got {metric!r}")
    return name, int(cutoff)


def per_query_scores(
    run: Mapping[str, Sequence[str]], qrels: Mapping[str, Qrels], metric: str
) -> dict[str, float]:
    """Score every query that has a relevant document, as :func:`evaluate_retrieval` does.

    Queries missing from ``run`` score 0, so the mean of the returned values equals
    the corresponding entry of :func:`~rag_lab.eval.retrieval.evaluate_retrieval`.
    """
    name, k = parse_metric(metric)
    fn = _METRICS[name]
    return {
        qid: fn(run.get(qid, []), judgements, k)
        for qid, judgements in qrels.items()
        if any(grade > 0 for grade in judgements.values())
    }


def _differences(system: Sequence[float], baseline: Sequence[float]) -> NDArray[np.float64]:
    a = np.asarray(system, dtype=np.float64)
    b = np.asarray(baseline, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"need two equally long 1-d score lists, got {a.shape} and {b.shape}")
    if a.size == 0:
        raise ValueError("need at least one query")
    return a - b


def paired_randomization_test(
    system: Sequence[float],
    baseline: Sequence[float],
    resamples: int = 10_000,
    seed: int = 0,
) -> float:
    """Two-sided paired randomization (sign-flip) test of the mean score difference.

    Returns ``(1 + #{|mean(s * d)| >= |mean(d)|}) / (1 + resamples)`` over random
    sign vectors ``s``, which is never 0 and stays a valid p-value for a finite
    number of resamples (Phipson and Smyth, 2010). Identical scores give 1.0.
    """
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    diff = _differences(system, baseline)
    observed = abs(diff.mean())
    # Guard against float noise making the observed statistic beat itself.
    threshold = observed - 1e-12
    rng = np.random.default_rng(seed)
    hits = 0
    remaining = resamples
    while remaining:
        n = min(remaining, _BATCH)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n, diff.size))
        hits += int((np.abs((signs * diff).mean(axis=1)) >= threshold).sum())
        remaining -= n
    return (hits + 1) / (resamples + 1)


def paired_bootstrap_ci(
    system: Sequence[float],
    baseline: Sequence[float],
    confidence: float = 0.95,
    resamples: int = 10_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of ``system - baseline`` over queries."""
    if not 0 < confidence < 1:
        raise ValueError("confidence must be in (0, 1)")
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    diff = _differences(system, baseline)
    rng = np.random.default_rng(seed)
    means: list[NDArray[np.float64]] = []
    remaining = resamples
    while remaining:
        n = min(remaining, _BATCH)
        idx = rng.integers(0, diff.size, size=(n, diff.size))
        means.append(diff[idx].mean(axis=1))
        remaining -= n
    alpha = (1 - confidence) / 2
    low, high = np.quantile(np.concatenate(means), [alpha, 1 - alpha])
    return float(low), float(high)


@dataclass(frozen=True)
class PairedComparison:
    """A system compared with a baseline on one metric over the same queries."""

    system: str
    baseline: str
    metric: str
    queries: int
    system_mean: float
    baseline_mean: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float

    def to_json(self) -> dict[str, str | int | float]:
        """A JSON-serialisable dict of all fields."""
        return asdict(self)


def compare_runs(
    runs: Mapping[str, Mapping[str, Sequence[str]]],
    qrels: Mapping[str, Qrels],
    baseline: str,
    metric: str = "ndcg@10",
    resamples: int = 10_000,
    seed: int = 0,
) -> list[PairedComparison]:
    """Compare every run in ``runs`` except ``baseline`` against ``baseline``, in input order.

    ``runs`` maps a retriever name to its rankings (query id -> ranked doc ids).
    Each comparison uses the same ``seed``, so results do not depend on order.
    """
    if baseline not in runs:
        raise KeyError(f"baseline {baseline!r} not among {sorted(runs)}")
    base = per_query_scores(runs[baseline], qrels, metric)
    query_ids = list(base)
    base_scores = [base[q] for q in query_ids]
    out: list[PairedComparison] = []
    for name, run in runs.items():
        if name == baseline:
            continue
        scores_by_query = per_query_scores(run, qrels, metric)
        scores = [scores_by_query[q] for q in query_ids]
        low, high = paired_bootstrap_ci(scores, base_scores, resamples=resamples, seed=seed)
        out.append(
            PairedComparison(
                system=name,
                baseline=baseline,
                metric=metric,
                queries=len(query_ids),
                system_mean=float(np.mean(scores)),
                baseline_mean=float(np.mean(base_scores)),
                delta=float(np.mean(scores) - np.mean(base_scores)),
                ci_low=low,
                ci_high=high,
                p_value=paired_randomization_test(
                    scores, base_scores, resamples=resamples, seed=seed
                ),
            )
        )
    return out


def compare_scores(
    scores: Mapping[str, Mapping[str, float | None]],
    baseline: str,
    metric: str,
    resamples: int = 10_000,
    seed: int = 0,
) -> list[PairedComparison]:
    """Compare per-query scores of every system with ``baseline``, in input order.

    ``scores`` maps a system name to ``query id -> score``; ``None`` (or a missing
    query) means "not scored", and each comparison uses only the queries scored for
    both systems. Systems sharing no scored query with the baseline are left out.
    """
    if baseline not in scores:
        raise KeyError(f"baseline {baseline!r} not among {sorted(scores)}")
    base = scores[baseline]
    out: list[PairedComparison] = []
    for name, system in scores.items():
        if name == baseline:
            continue
        pairs = [
            (s, b) for q, b in base.items() if b is not None and (s := system.get(q)) is not None
        ]
        if not pairs:
            continue
        sys_scores = [s for s, _ in pairs]
        base_scores = [b for _, b in pairs]
        low, high = paired_bootstrap_ci(sys_scores, base_scores, resamples=resamples, seed=seed)
        out.append(
            PairedComparison(
                system=name,
                baseline=baseline,
                metric=metric,
                queries=len(pairs),
                system_mean=float(np.mean(sys_scores)),
                baseline_mean=float(np.mean(base_scores)),
                delta=float(np.mean(sys_scores) - np.mean(base_scores)),
                ci_low=low,
                ci_high=high,
                p_value=paired_randomization_test(
                    sys_scores, base_scores, resamples=resamples, seed=seed
                ),
            )
        )
    return out
