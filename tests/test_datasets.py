from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from typer.testing import CliRunner

from rag_lab.cli import app
from rag_lab.datasets import available_datasets, get_loader, load_beir_files, load_dataset
from rag_lab.datasets.beir import BeirLoader, read_documents, read_qrels

TINY = Path(__file__).parent / "fixtures" / "beir_tiny"


def test_reads_corpus_with_unicode_and_empty_title() -> None:
    docs = {d.id: d for d in read_documents(TINY)}
    assert list(docs) == ["a", "b", "c", "d"]
    assert docs["a"].title == "Alpha"
    assert docs["b"].title is None
    assert "äöü ß" in docs["b"].text


def test_reads_graded_qrels() -> None:
    qrels = read_qrels(TINY / "qrels" / "test.tsv")
    assert qrels["1"] == {"a": 1, "c": 0}
    assert qrels["2"] == {"b": 2, "a": 1}


def test_keeps_only_queries_with_a_positive_judgement() -> None:
    ds = load_beir_files(
        "tiny", corpus_path=TINY, queries_path=TINY, qrels_path=TINY / "qrels" / "test.tsv"
    )
    # 3: only grade 0; 4: no qrels; 5: points at a document missing from the corpus
    assert [q.id for q in ds.queries] == ["1", "2"]
    assert ds.qrels == {"1": {"a": 1, "c": 0}, "2": {"b": 2, "a": 1}}
    assert len(ds.corpus) == 4


def test_limit_keeps_first_queries_in_file_order() -> None:
    ds = load_beir_files("tiny", TINY, TINY, TINY / "qrels" / "test.tsv", limit=1)
    assert [q.id for q in ds.queries] == ["1"]


def test_corpus_limit_keeps_judged_docs_and_fills_with_distractors() -> None:
    qrels = TINY / "qrels" / "test.tsv"
    ds = load_beir_files("tiny", TINY, TINY, qrels, limit=1, corpus_limit=3)
    # judged for query 1: a, c; one distractor in corpus order: b
    assert [d.id for d in ds.corpus] == ["a", "b", "c"]
    # judged docs are never dropped, even when they exceed the budget
    ds = load_beir_files("tiny", TINY, TINY, qrels, corpus_limit=1)
    assert {d.id for d in ds.corpus} == {"a", "b", "c"}


def test_limit_zero_and_negative() -> None:
    qrels = TINY / "qrels" / "test.tsv"
    assert load_beir_files("tiny", TINY, TINY, qrels, limit=0).queries == []
    with pytest.raises(ValueError):
        load_beir_files("tiny", TINY, TINY, qrels, limit=-1)


def test_reads_hf_parquet_layout(tmp_path: Path) -> None:
    rows = {"_id": ["x", "y"], "title": ["", "Why"], "text": ["ex", "why"]}
    (tmp_path / "corpus").mkdir()
    (tmp_path / "queries").mkdir()
    pq.write_table(pa.table(rows), tmp_path / "corpus" / "corpus-00000-of-00001.parquet")
    pq.write_table(
        pa.table({"_id": ["q"], "title": [""], "text": ["query?"]}),
        tmp_path / "queries" / "queries-00000-of-00001.parquet",
    )
    qrels = tmp_path / "test.tsv"
    qrels.write_text("query-id\tcorpus-id\tscore\nq\ty\t1\n", encoding="utf-8")
    ds = load_beir_files("pq", tmp_path, tmp_path, qrels)
    assert [d.id for d in ds.corpus] == ["x", "y"]
    assert ds.corpus[0].title is None
    assert ds.queries[0].text == "query?"


def test_rejects_bad_qrels_header(tmp_path: Path) -> None:
    bad = tmp_path / "bad.tsv"
    bad.write_text("q\td\t1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="header"):
        read_qrels(bad)


def test_missing_corpus_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_documents(tmp_path)


def test_synthetic_dataset() -> None:
    ds = load_dataset("synthetic")
    assert len(ds.corpus) == 6
    assert [q.id for q in ds.queries] == ["q1", "q2", "q3", "q4", "q5"]
    assert ds.stats()["judgements"] == 8
    small = load_dataset("synthetic", limit=2, corpus_limit=3)
    assert [q.id for q in small.queries] == ["q1", "q2"]
    assert [d.id for d in small.corpus] == ["d1", "d2", "d3"]


def test_registry() -> None:
    assert set(available_datasets()) == {"fiqa", "scifact", "synthetic"}
    assert isinstance(get_loader("fiqa"), BeirLoader)
    with pytest.raises(KeyError):
        get_loader("nope")


def test_cli_data_stats() -> None:
    runner = CliRunner()
    result = runner.invoke(app, ["data", "stats", "synthetic", "--limit", "2"])
    assert result.exit_code == 0, result.output
    assert "queries: 2" in result.stdout
    assert runner.invoke(app, ["data", "stats", "nope"]).exit_code != 0
    listed = runner.invoke(app, ["data", "list"])
    assert "scifact" in listed.stdout


@pytest.mark.integration
@pytest.mark.parametrize("name", ["scifact", "fiqa"])
def test_beir_from_offline_cache(name: str) -> None:
    ds = load_dataset(name, limit=5, corpus_limit=200)
    assert len(ds.queries) == 5
    assert len(ds.corpus) <= 200 + sum(len(q.relevant_doc_ids) for q in ds.queries)
    doc_ids = {d.id for d in ds.corpus}
    assert all(set(q.relevant_doc_ids) <= doc_ids for q in ds.queries)
