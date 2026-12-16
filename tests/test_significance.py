import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from rag_lab.cli import app
from rag_lab.eval.config import RetrievalEvalConfig
from rag_lab.eval.retrieval import evaluate_retrieval
from rag_lab.eval.runner import run_retrieval_eval, write_report
from rag_lab.eval.significance import (
    compare_runs,
    paired_bootstrap_ci,
    paired_randomization_test,
    parse_metric,
    per_query_scores,
)

ROOT = Path(__file__).resolve().parents[1]

QRELS = {"q1": {"a": 1}, "q2": {"b": 2, "c": 1}, "q3": {"x": 0}}
RUN_GOOD = {"q1": ["a", "z"], "q2": ["b", "c"], "q3": ["x"]}
RUN_BAD = {"q1": ["z", "a"], "q2": ["c"]}


def _exact_p(system: list[float], baseline: list[float]) -> float:
    """Two-sided sign-flip p-value by full enumeration of the 2^n sign vectors."""
    diff = np.asarray(system) - np.asarray(baseline)
    observed = abs(diff.mean())
    flips = [
        abs((np.asarray(s) * diff).mean()) for s in itertools.product([-1, 1], repeat=len(diff))
    ]
    return float(np.mean([f >= observed - 1e-12 for f in flips]))


def test_parse_metric() -> None:
    assert parse_metric("ndcg@10") == ("ndcg", 10)
    assert parse_metric("recall@100") == ("recall", 100)
    for bad in ["ndcg", "ndcg@0", "map@10", "ndcg@x"]:
        with pytest.raises(ValueError):
            parse_metric(bad)


def test_per_query_scores_skip_unjudged_and_match_evaluate() -> None:
    scores = per_query_scores(RUN_BAD, QRELS, "mrr@2")
    assert scores == {"q1": 0.5, "q2": 1.0}  # q3 has no relevant document
    assert per_query_scores({}, QRELS, "ndcg@5") == {"q1": 0.0, "q2": 0.0}
    for run in (RUN_GOOD, RUN_BAD):
        for metric in ("ndcg@1", "recall@2", "mrr@2"):
            mean = float(np.mean(list(per_query_scores(run, QRELS, metric).values())))
            assert mean == pytest.approx(evaluate_retrieval(run, QRELS, ks=[1, 2])[metric])


def test_randomization_identical_scores_give_one() -> None:
    assert paired_randomization_test([0.1, 0.5, 0.9], [0.1, 0.5, 0.9], resamples=100) == 1.0


def test_randomization_close_to_exact_enumeration() -> None:
    system = [0.9, 0.8, 0.7, 0.6, 0.65, 0.3, 0.5, 0.2]
    baseline = [0.5, 0.6, 0.6, 0.7, 0.4, 0.3, 0.1, 0.25]
    exact = _exact_p(system, baseline)
    assert 0.05 < exact < 0.5  # a case that is neither trivial nor extreme
    sampled = paired_randomization_test(system, baseline, resamples=20_000, seed=1)
    assert sampled == pytest.approx(exact, abs=0.01)


def test_randomization_properties() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(size=200)
    better = list(base + 0.1)
    # every sign flip but the identity has a smaller |mean|: p is the floor 1/(R+1)
    assert paired_randomization_test(better, list(base), resamples=999) == pytest.approx(1 / 1000)
    a, b = list(rng.uniform(size=50)), list(rng.uniform(size=50))
    p = paired_randomization_test(a, b, resamples=500, seed=3)
    assert p == paired_randomization_test(b, a, resamples=500, seed=3)  # two-sided
    assert p == paired_randomization_test(a, b, resamples=500, seed=3)  # seeded


def test_score_validation() -> None:
    with pytest.raises(ValueError):
        paired_randomization_test([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_randomization_test([], [])
    with pytest.raises(ValueError):
        paired_randomization_test([1.0], [0.0], resamples=0)
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1.0], [0.0], confidence=1.0)


def test_bootstrap_ci() -> None:
    assert paired_bootstrap_ci([0.5, 0.7], [0.3, 0.5], resamples=200) == pytest.approx((0.2, 0.2))
    rng = np.random.default_rng(1)
    base = rng.uniform(size=300)
    system = base + rng.normal(0.05, 0.1, size=300)
    low, high = paired_bootstrap_ci(list(system), list(base), resamples=2000)
    assert low < float(np.mean(system - base)) < high
    assert 0 < low < 0.05 < high < 0.1
    wide = paired_bootstrap_ci(list(system), list(base), confidence=0.99, resamples=2000)
    assert wide[0] < low and wide[1] > high


def test_compare_runs() -> None:
    runs = {"bad": RUN_BAD, "good": RUN_GOOD}
    (cmp,) = compare_runs(runs, QRELS, baseline="bad", metric="mrr@2", resamples=100)
    assert (cmp.system, cmp.baseline, cmp.queries) == ("good", "bad", 2)
    assert cmp.system_mean == 1.0 and cmp.baseline_mean == 0.75
    assert cmp.delta == pytest.approx(0.25)
    assert cmp.ci_low <= cmp.delta <= cmp.ci_high
    assert 0 < cmp.p_value <= 1
    assert json.loads(json.dumps(cmp.to_json()))["system"] == "good"
    with pytest.raises(KeyError):
        compare_runs(runs, QRELS, baseline="missing")


def _config(**significance: object) -> RetrievalEvalConfig:
    cfg = RetrievalEvalConfig.from_yaml(ROOT / "configs" / "retrieval_synthetic.yaml")
    data = cfg.model_dump()
    data["significance"] = significance
    return RetrievalEvalConfig.model_validate(data)


def test_config_validates_significance() -> None:
    assert _config(baseline="bm25", metric="ndcg@3").significance is not None
    with pytest.raises(ValidationError, match="not a retriever"):
        _config(baseline="nope", metric="ndcg@3")
    with pytest.raises(ValidationError, match="must be one of ks"):
        _config(baseline="bm25", metric="ndcg@10")
    with pytest.raises(ValidationError):
        _config(baseline="bm25", metric="ndcg")


def test_report_includes_paired_tests(tmp_path: Path) -> None:
    cfg = _config(baseline="hashing", metric="ndcg@3", resamples=200)
    report = run_retrieval_eval(cfg.model_copy(update={"output_dir": tmp_path}))
    assert [c.system for c in report.comparisons] == ["bm25", "bm25+hashing"]
    by_name = {r.name: r.metrics for r in report.results}
    for c in report.comparisons:
        assert c.system_mean == pytest.approx(by_name[c.system]["ndcg@3"])
        assert c.baseline_mean == pytest.approx(by_name["hashing"]["ndcg@3"])
    markdown = report.to_markdown()
    assert "Paired tests against `hashing` on ndcg@3" in markdown
    assert "| hashing (baseline) |" in markdown
    run_dir = write_report(report)
    saved = json.loads((run_dir / "results.json").read_text())
    assert [s["system"] for s in saved["significance"]] == ["bm25", "bm25+hashing"]


def test_report_without_significance_has_no_tests(tmp_path: Path) -> None:
    cfg = RetrievalEvalConfig.from_yaml(ROOT / "configs" / "retrieval_synthetic.yaml")
    report = run_retrieval_eval(cfg.model_copy(update={"output_dir": tmp_path}))
    assert report.comparisons == []
    assert "Paired tests" not in report.to_markdown()
    assert report.to_json()["significance"] == []


def test_cli_eval_compare(tmp_path: Path) -> None:
    cfg = RetrievalEvalConfig.from_yaml(ROOT / "configs" / "retrieval_synthetic.yaml")
    run_dir = write_report(run_retrieval_eval(cfg.model_copy(update={"output_dir": tmp_path})))
    runner = CliRunner()
    args = ["eval", "compare", str(run_dir), "--baseline", "bm25", "--metric", "recall@5"]
    result = runner.invoke(app, [*args, "--resamples", "100"])
    assert result.exit_code == 0, result.output
    assert "| bm25 (baseline) |" in result.stdout
    assert "| hashing |" in result.stdout and "| bm25+hashing |" in result.stdout
    bad_baseline = ["eval", "compare", str(run_dir), "--baseline", "nope"]
    assert runner.invoke(app, bad_baseline).exit_code != 0
    assert runner.invoke(app, [*args[:-1], "bogus"]).exit_code != 0
