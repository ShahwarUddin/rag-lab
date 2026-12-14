import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from rag_lab.cli import app
from rag_lab.eval.config import RetrievalEvalConfig
from rag_lab.eval.fusion import (
    best_setting,
    fuse_doc_rankings,
    sparse_weight_grid,
    sweep_rrf,
    tune_from_run,
)
from rag_lab.eval.runner import run_retrieval_eval, write_report
from rag_lab.index import reciprocal_rank_fusion
from rag_lab.models import Chunk, RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]


def _hits(*doc_ids: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(chunk=Chunk(id=d, doc_id=d, text=d, position=0), score=0.0, rank=r)
        for r, d in enumerate(doc_ids, start=1)
    ]


def test_fuse_doc_rankings_hand_computed() -> None:
    # rrf_k=0: a = 1/1 + 0.5/2 = 1.25, b = 1/2 + 0.5/1 = 1.0, c = 0.5/3
    fused = fuse_doc_rankings([["a", "b"], ["b", "a", "c"]], weights=[1.0, 0.5], rrf_k=0)
    assert fused == ["a", "b", "c"]
    # weight 0 for the first list: its order no longer matters
    assert fuse_doc_rankings([["a", "b"], ["b", "a"]], weights=[0.0, 1.0]) == ["b", "a"]


def test_fuse_doc_rankings_matches_chunk_level_rrf() -> None:
    lists = [["d3", "d1", "d2"], ["d1", "d4"], ["d2", "d3", "d5"]]
    weights = [0.3, 1.0, 0.7]
    expected = reciprocal_rank_fusion([_hits(*x) for x in lists], k=10, weights=weights)
    assert fuse_doc_rankings(lists, weights) == [h.chunk.id for h in expected]


def test_fuse_doc_rankings_validates() -> None:
    with pytest.raises(ValueError):
        fuse_doc_rankings([["a"]], weights=[1.0, 1.0])
    with pytest.raises(ValueError):
        fuse_doc_rankings([["a"]], weights=[1.0], rrf_k=-1)


def test_sweep_finds_the_weight_that_drops_a_bad_retriever() -> None:
    qrels = {"q1": {"good": 1}, "q2": {"good2": 1}}
    bad = {"q1": ["x", "y", "good"], "q2": ["z", "good2"]}
    dense = {"q1": ["good", "x"], "q2": ["good2", "z"]}
    settings = sweep_rrf([bad, dense], qrels, sparse_weight_grid(4), rrf_ks=(1, 60), ks=(1,))
    assert len(settings) == 5 * 2
    best = best_setting(settings, "ndcg@1")
    assert best.metrics["ndcg@1"] == 1.0
    assert best.weights[0] < 1.0
    equal = next(s for s in settings if s.weights == (1.0, 1.0) and s.rrf_k == 1)
    assert equal.metrics["ndcg@1"] < 1.0


def test_grid_and_best_validation() -> None:
    assert sparse_weight_grid(2) == [(0.0, 1.0), (0.5, 1.0), (1.0, 1.0)]
    with pytest.raises(ValueError):
        sparse_weight_grid(0)
    with pytest.raises(ValueError):
        best_setting([], "ndcg@10")


def _synthetic_run(tmp_path: Path) -> Path:
    cfg = RetrievalEvalConfig.from_yaml(ROOT / "configs" / "retrieval_synthetic.yaml")
    report = run_retrieval_eval(cfg.model_copy(update={"output_dir": tmp_path}))
    return write_report(report)


def test_tune_from_run(tmp_path: Path) -> None:
    run_dir = _synthetic_run(tmp_path)
    settings, best = tune_from_run(run_dir, ["bm25", "hashing"], metric="ndcg@3", steps=2)
    assert [s.weights for s in settings] == [(0.0, 1.0), (0.5, 1.0), (1.0, 1.0)]
    # weight 0 on bm25 reproduces the hashing retriever alone
    saved = json.loads((run_dir / "results.json").read_text())["results"]
    hashing = next(r for r in saved if r["name"] == "hashing")["metrics"]
    assert settings[0].metrics["ndcg@3"] == pytest.approx(hashing["ndcg@3"])
    assert best.metrics["ndcg@3"] >= hashing["ndcg@3"]
    with pytest.raises(KeyError):
        tune_from_run(run_dir, ["bm25", "nope"])
    with pytest.raises(ValueError):
        tune_from_run(run_dir, ["bm25", "hashing"], metric="ndcg")


def test_cli_eval_fusion(tmp_path: Path) -> None:
    run_dir = _synthetic_run(tmp_path)
    runner = CliRunner()
    args = ["eval", "fusion", str(run_dir), "-c", "bm25", "-c", "hashing"]
    result = runner.invoke(app, [*args, "--steps", "2", "--rrf-k", "10", "--rrf-k", "60"])
    assert result.exit_code == 0, result.output
    assert "best: weights=" in result.stdout
    assert result.stdout.count("| 0.5, 1 |") == 2
    assert runner.invoke(app, ["eval", "fusion", str(run_dir), "-c", "bm25"]).exit_code != 0
    assert runner.invoke(app, [*args, "--metric", "bogus"]).exit_code != 0
