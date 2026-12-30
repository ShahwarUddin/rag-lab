import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from rag_lab.cli import app
from rag_lab.datasets import scifact_claims
from rag_lab.datasets.scifact_claims import ClaimLabel, load_claim_labels, read_claim_labels
from rag_lab.eval.verdicts import (
    VerdictItem,
    claim_of,
    classify_stance,
    per_claim_correct,
    predicted_label,
    read_verdict_items,
    score_verdicts,
    verdicts_markdown,
)

ABSTAIN = "I don't know based on the provided context."


@pytest.mark.parametrize(
    ("text", "stance"),
    [
        ("The claim is supported by the passages [1]. Passage [1] reports ...", "support"),
        ("The passages support the claim: [2] shows a lower risk.", "support"),
        ("The claim is refuted by the passages [1][3].", "contradict"),
        ("The claim is contradicted by passage [2].", "contradict"),
        ("The claim is not supported but rather contradicted by the passages.", "contradict"),
        ("The claim is partially supported by the passages. [1] supports part.", "mixed"),
        ("The claim is not directly supported or refuted by the passages.", "none"),
        ("The passages do not explicitly state that X causes Y. So it is refuted.", "none"),
        ("The claim is not supported by the provided passages.", "none"),
        ("Passage [1] describes a cohort. The claim is refuted by it.", "contradict"),
        ("Cells were counted in two cohorts.", "unclear"),
        ("", "unclear"),
    ],
)
def test_classify_stance(text: str, stance: str) -> None:
    assert classify_stance(text) == stance


def test_classify_stance_ignores_the_claims_own_words() -> None:
    claim = "CHEK2 is not associated with breast cancer."
    answer = "The claim that CHEK2 is not associated with breast cancer is supported [1]."
    assert classify_stance(answer, claim) == "support"
    quoted = 'The claim "Headaches do not show any link" is refuted by the passages.'
    assert classify_stance(quoted) == "contradict"


def test_predicted_label() -> None:
    assert predicted_label(True, "support") == "NEI"
    assert predicted_label(False, "none") == "NEI"
    assert predicted_label(False, "support") == "SUPPORT"
    assert predicted_label(False, "contradict") == "CONTRADICT"
    assert predicted_label(False, "mixed") is None
    assert predicted_label(False, "unclear") is None


def test_claim_of() -> None:
    assert claim_of("Supported or refuted? Claim: Water is wet.") == "Water is wet."
    assert claim_of("What is the capital of France?") == ""


def _items() -> list[VerdictItem]:
    return [
        ("SUPPORT", False, "The claim is supported [1].", ""),
        ("SUPPORT", True, ABSTAIN, ""),
        ("CONTRADICT", False, "The claim is refuted [1].", ""),
        ("CONTRADICT", False, "The claim is partially supported [1].", ""),
        ("NEI", True, ABSTAIN, ""),
        ("NEI", False, "The claim is not directly supported or refuted.", ""),
        ("NEI", False, "The claim is supported [2].", ""),
    ]


def test_score_verdicts_counts_abstentions_per_label() -> None:
    stats = score_verdicts(_items())
    rows = {r.label: r for r in stats.rows}
    assert stats.claims == 7
    assert (rows["SUPPORT"].claims, rows["SUPPORT"].abstained, rows["SUPPORT"].correct) == (2, 1, 1)
    assert rows["CONTRADICT"].verdicts == {"CONTRADICT": 1, "mixed": 1}
    assert rows["NEI"].verdicts == {"abstained": 1, "NEI": 1, "SUPPORT": 1}
    assert stats.accuracy == pytest.approx(4 / 7)
    assert stats.abstentions == 2
    assert stats.abstention_precision == pytest.approx(0.5)
    assert stats.nei_recall == pytest.approx(2 / 3)
    assert stats.no_verdict == 1
    lines = verdicts_markdown({"p": stats})
    assert "| p | 2/2/3 | 50% | 0% | 33% | 50% | 50% | 67% |" in lines
    assert "| p | 0.57 | 2 | 0.50 | 0.67 | 1 |" in lines


def test_score_verdicts_empty() -> None:
    stats = score_verdicts([])
    assert stats.claims == 0
    assert stats.accuracy is None and stats.abstention_precision is None


def _write_claims(path: Path) -> Path:
    table = pa.table(
        {
            "id": [1, 3, 3, 42, 7, 7],
            "claim": ["a", "b", "b", "c", "d", "d"],
            "evidence_doc_id": ["", "10", "10", "20", "30", "31"],
            "evidence_label": ["", "SUPPORT", "SUPPORT", "CONTRADICT", "SUPPORT", "CONTRADICT"],
        }
    )
    pq.write_table(table, path)
    return path


def test_read_claim_labels(tmp_path: Path) -> None:
    labels = read_claim_labels(_write_claims(tmp_path / "claims.parquet"))
    # claim 7 has disagreeing documents and is left out
    assert labels == {"1": "NEI", "3": "SUPPORT", "42": "CONTRADICT"}


def test_read_claim_labels_rejects_unknown_labels(tmp_path: Path) -> None:
    path = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"id": [1], "evidence_label": ["MAYBE"]}), path)
    with pytest.raises(ValueError, match="MAYBE"):
        read_claim_labels(path)


def test_load_claim_labels_knows_only_labelled_splits() -> None:
    with pytest.raises(ValueError, match="train and test"):
        load_claim_labels("dev")


def _write_run(directory: Path, dataset: str = "scifact") -> Path:
    directory.mkdir()
    question = "Is the following claim supported or refuted? Claim: X is not Y."
    rows = [
        ("p1", "1", ABSTAIN, True),
        ("p1", "3", "The claim that X is not Y is supported [1].", False),
        ("p1", "99", "The claim is supported [1].", False),
        ("p2", "1", "The claim is supported [1].", False),
        ("p2", "3", "The claim is supported [1].", False),
    ]
    with (directory / "answers.jsonl").open("w", encoding="utf-8") as fh:
        for pipeline, qid, text, abstained in rows:
            record = {
                "pipeline": pipeline,
                "query_id": qid,
                "question": question,
                "answer": {"text": text, "abstained": abstained},
            }
            fh.write(json.dumps(record) + "\n")
    results = {"config": {"dataset": {"name": dataset, "split": "test"}}}
    (directory / "results.json").write_text(json.dumps(results), encoding="utf-8")
    return directory


LABELS: dict[str, ClaimLabel] = {"1": "NEI", "3": "SUPPORT"}


def test_read_verdict_items_and_per_claim_correct(tmp_path: Path) -> None:
    items, unlabelled = read_verdict_items(_write_run(tmp_path / "run") / "answers.jsonl", LABELS)
    assert unlabelled == 1
    assert list(items) == ["p1", "p2"]
    assert items["p1"]["3"][3] == "X is not Y."
    assert per_claim_correct(items["p1"]) == {"1": 1.0, "3": 1.0}
    assert per_claim_correct(items["p2"]) == {"1": 0.0, "3": 1.0}


def test_eval_verdicts_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scifact_claims, "load_claim_labels", lambda split: LABELS)
    run = _write_run(tmp_path / "run")
    result = CliRunner().invoke(
        app, ["eval", "verdicts", str(run), "--baseline", "p1", "--resamples", "50", "--write"]
    )
    assert result.exit_code == 0, result.output
    assert "| p1 | 1.00 | 1 | 1.00 | 1.00 | 0 |" in result.stdout
    assert "1 answers to unlabelled claims were skipped." in result.stdout
    assert "Paired tests against `p1`" in result.stdout
    assert (run / "verdicts.md").read_text(encoding="utf-8").startswith("| pipeline |")

    bad = CliRunner().invoke(app, ["eval", "verdicts", str(run), "--baseline", "nope"])
    assert bad.exit_code != 0
    fiqa = CliRunner().invoke(app, ["eval", "verdicts", str(_write_run(tmp_path / "f", "fiqa"))])
    assert fiqa.exit_code != 0
