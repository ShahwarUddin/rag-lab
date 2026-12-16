import json
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from rag_lab.cli import app
from rag_lab.datasets import load_dataset
from rag_lab.eval.config import RetrievalEvalConfig
from rag_lab.eval.runner import make_chunks, run_retrieval_eval, write_report

ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "configs" / "retrieval_synthetic.yaml"


# --- config -----------------------------------------------------------------


def _config(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "name": "t",
        "dataset": {"name": "synthetic"},
        "cache_dir": None,
        "retrievers": [
            {"type": "bm25", "name": "bm25"},
            {"type": "dense", "name": "h", "embedder": "hashing"},
            {"type": "hybrid", "name": "mix", "components": ["bm25", "h"]},
        ],
    }
    base.update(overrides)
    return base


def test_config_parses_shipped_yaml_files() -> None:
    for path in sorted((ROOT / "configs").glob("retrieval_*.yaml")):
        cfg = RetrievalEvalConfig.from_yaml(path)
        assert cfg.name == path.stem


@pytest.mark.parametrize(
    "retrievers",
    [
        [{"type": "hybrid", "name": "mix", "components": ["bm25"]}],  # forward reference
        [{"type": "bm25", "name": "x"}, {"type": "bm25", "name": "x"}],  # duplicate
        [
            {"type": "bm25", "name": "bm25"},
            {"type": "hybrid", "name": "m", "components": ["bm25"], "weights": [1, 2]},
        ],
        [{"type": "splade", "name": "s"}],  # unknown type
        [{"type": "bm25", "name": "b", "typo": 1}],  # unknown field
    ],
)
def test_config_rejects_invalid_retrievers(retrievers: list[dict[str, object]]) -> None:
    with pytest.raises(ValidationError):
        RetrievalEvalConfig.model_validate(_config(retrievers=retrievers))


def test_config_depth_defaults_to_max_k() -> None:
    cfg = RetrievalEvalConfig.model_validate(_config(ks=[3, 1]))
    assert cfg.depth == 3
    assert RetrievalEvalConfig.model_validate(_config(candidates=50)).depth == 50
    with pytest.raises(ValidationError):
        RetrievalEvalConfig.model_validate(_config(ks=[0]))


# --- runner and CLI ---------------------------------------------------------


def test_runner_scores_synthetic_dataset(tmp_path: Path) -> None:
    cfg = RetrievalEvalConfig.model_validate(_config(ks=[1, 5], output_dir=tmp_path))
    report = run_retrieval_eval(cfg)
    assert [r.name for r in report.results] == ["bm25", "h", "mix"]
    assert report.num_chunks == 6
    bm25 = report.results[0]
    # BM25 finds every relevant doc except d1 for q3 (no shared term): (4 + 0.5) / 5
    assert bm25.metrics["recall@5"] == pytest.approx(0.9)
    assert bm25.metrics["mrr@1"] == pytest.approx(1.0)
    assert set(bm25.rankings) == {"q1", "q2", "q3", "q4", "q5"}

    run_dir = write_report(report, now=datetime(2026, 12, 14, 9, 30))
    assert run_dir == tmp_path / "20261214-093000-t"
    saved = json.loads((run_dir / "results.json").read_text())
    assert saved["results"][2]["name"] == "mix"
    assert saved["config"]["retrievers"][2]["components"] == ["bm25", "h"]
    table = (run_dir / "results.md").read_text()
    assert "| bm25 |" in table and "ndcg@5" in table
    assert json.loads((run_dir / "rankings.json").read_text())["h"]["q1"][0] == "d1"


def test_runner_with_chunker(tmp_path: Path) -> None:
    cfg = RetrievalEvalConfig.model_validate(
        _config(
            chunker={"name": "fixed", "params": {"size": 4, "overlap": 0, "unit": "tokens"}},
            output_dir=tmp_path,
            candidates=20,
        )
    )
    report = run_retrieval_eval(cfg)
    assert report.num_chunks > 6
    assert report.results[0].metrics["recall@10"] == pytest.approx(0.9)


def test_make_chunks_prepends_titles() -> None:
    dataset = load_dataset("synthetic")
    titles = {d.id: d.title for d in dataset.corpus}
    chunker = {"name": "fixed", "params": {"size": 4, "overlap": 0}}
    with_titles = make_chunks(RetrievalEvalConfig.model_validate(_config(chunker=chunker)), dataset)
    without = make_chunks(
        RetrievalEvalConfig.model_validate(_config(chunker={**chunker, "prepend_title": False})),
        dataset,
    )
    assert len(with_titles) == len(without) > len(dataset.corpus)
    for titled, plain in zip(with_titles, without, strict=True):
        title = titles[plain.doc_id]
        assert titled.text == (f"{title} {plain.text}" if title else plain.text)
        assert titled.metadata == plain.metadata
    # a document that fits in one chunk gets exactly the whole-document text,
    # so embedding caches are shared with unchunked runs
    big = {"name": "recursive", "params": {"size": 1000}}
    single = make_chunks(RetrievalEvalConfig.model_validate(_config(chunker=big)), dataset)
    whole = make_chunks(RetrievalEvalConfig.model_validate(_config()), dataset)
    assert [c.text for c in single] == [c.text for c in whole]


def test_cli_eval_retrieval(tmp_path: Path) -> None:
    result = CliRunner().invoke(
        app,
        ["eval", "retrieval", "--config", str(SYNTHETIC), "--output-dir", str(tmp_path)],
    )
    assert result.exit_code == 0, result.output
    assert "| bm25+hashing |" in result.stdout
    (run_dir,) = tmp_path.iterdir()
    assert run_dir.name.endswith("-retrieval_synthetic")
    assert {p.name for p in run_dir.iterdir()} == {"results.json", "results.md", "rankings.json"}


def test_cli_eval_retrieval_rejects_bad_config(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: x\ndataset: {name: synthetic}\nretrievers: []\n")
    result = CliRunner().invoke(app, ["eval", "retrieval", "--config", str(bad)])
    assert result.exit_code != 0
