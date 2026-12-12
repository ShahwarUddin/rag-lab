"""BEIR datasets: corpus, queries and qrels read from files or the offline Hugging Face cache.

The Hugging Face mirrors split a BEIR dataset over two repositories:
``BeIR/<name>`` holds ``corpus/*.parquet`` and ``queries/*.parquet`` (columns
``_id``, ``title``, ``text``) and ``BeIR/<name>-qrels`` holds one
``<split>.tsv`` per split (``query-id``, ``corpus-id``, ``score``). The original
BEIR zip layout uses ``corpus.jsonl`` / ``queries.jsonl``; both formats are read.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Iterator
from pathlib import Path

from rag_lab.datasets.base import RetrievalDataset
from rag_lab.models import Document, Query

Qrels = dict[str, dict[str, int]]


def _iter_records(path: Path) -> Iterator[dict[str, str]]:
    """Yield ``{_id, title, text}`` records from a ``.jsonl`` or ``.parquet`` file."""
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    yield json.loads(line)
    elif path.suffix == ".parquet":
        import pyarrow.parquet as pq

        table = pq.read_table(path)
        yield from table.to_pylist()
    else:
        raise ValueError(f"unsupported file type for BEIR records: {path}")


def _resolve(path: Path, name: str) -> list[Path]:
    """Return the record files for ``name`` (``corpus`` or ``queries``) under ``path``.

    ``path`` may be a single file or a directory containing ``<name>.jsonl`` or
    ``<name>/*.parquet`` shards.
    """
    if path.is_file():
        return [path]
    candidates = [path / f"{name}.jsonl", path / f"{name}.parquet"]
    found = [p for p in candidates if p.is_file()]
    found += sorted((path / name).glob("*.parquet")) if (path / name).is_dir() else []
    if not found:
        raise FileNotFoundError(f"no {name} file under {path}")
    return found


def read_documents(path: Path) -> list[Document]:
    """Read a BEIR corpus. Empty titles become ``None``."""
    docs: list[Document] = []
    for file in _resolve(path, "corpus"):
        for rec in _iter_records(file):
            title = rec.get("title") or None
            docs.append(Document(id=str(rec["_id"]), text=rec.get("text") or "", title=title))
    return docs


def read_query_texts(path: Path) -> dict[str, str]:
    """Read BEIR queries as ``query_id -> text``, preserving file order."""
    out: dict[str, str] = {}
    for file in _resolve(path, "queries"):
        for rec in _iter_records(file):
            out[str(rec["_id"])] = rec.get("text") or ""
    return out


def read_qrels(path: Path) -> Qrels:
    """Read a BEIR qrels TSV with a ``query-id  corpus-id  score`` header."""
    qrels: Qrels = {}
    with path.open(encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader, None)
        if header is None:
            return qrels
        if [h.strip() for h in header[:3]] != ["query-id", "corpus-id", "score"]:
            raise ValueError(f"unexpected qrels header in {path}: {header}")
        for lineno, row in enumerate(reader, start=2):
            if not row or not "".join(row).strip():
                continue
            if len(row) < 3:
                raise ValueError(f"{path}:{lineno}: expected 3 columns, got {row}")
            qrels.setdefault(row[0], {})[row[1]] = int(row[2])
    return qrels


def build_dataset(
    name: str,
    split: str,
    corpus: list[Document],
    query_texts: dict[str, str],
    qrels: Qrels,
    limit: int | None = None,
    corpus_limit: int | None = None,
) -> RetrievalDataset:
    """Join corpus, queries and qrels into a :class:`RetrievalDataset`.

    Only queries with at least one positive judgement in ``qrels`` are kept, in
    query-file order; ``limit`` then keeps the first ``limit`` of them.
    Judgements pointing at documents missing from the corpus are dropped.

    ``corpus_limit`` shrinks the corpus for fast runs without breaking the
    evaluation: every document judged for a kept query is always retained,
    and the remaining budget is filled with other documents in corpus order
    as distractors. If the judged documents alone exceed ``corpus_limit``,
    they are all kept anyway.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must be >= 0")
    if corpus_limit is not None and corpus_limit < 0:
        raise ValueError("corpus_limit must be >= 0")

    doc_ids = {d.id for d in corpus}
    queries: list[Query] = []
    for qid, text in query_texts.items():
        if limit is not None and len(queries) >= limit:
            break
        judged = {did: g for did, g in qrels.get(qid, {}).items() if did in doc_ids}
        if not any(g > 0 for g in judged.values()):
            continue
        queries.append(Query(id=qid, text=text, relevant_doc_ids=judged))

    if corpus_limit is not None:
        needed = {did for q in queries for did in q.relevant_doc_ids}
        budget = max(corpus_limit - len(needed), 0)
        kept: list[Document] = []
        for doc in corpus:
            if doc.id in needed:
                kept.append(doc)
            elif budget > 0:
                kept.append(doc)
                budget -= 1
        corpus = kept

    return RetrievalDataset(name=name, split=split, corpus=corpus, queries=queries)


def load_beir_files(
    name: str,
    corpus_path: Path,
    queries_path: Path,
    qrels_path: Path,
    split: str = "test",
    limit: int | None = None,
    corpus_limit: int | None = None,
) -> RetrievalDataset:
    """Load a BEIR dataset from explicit file or directory paths."""
    return build_dataset(
        name=name,
        split=split,
        corpus=read_documents(corpus_path),
        query_texts=read_query_texts(queries_path),
        qrels=read_qrels(qrels_path),
        limit=limit,
        corpus_limit=corpus_limit,
    )


class BeirLoader:
    """Loads ``BeIR/<name>`` and ``BeIR/<name>-qrels`` from the local Hugging Face cache.

    Nothing is downloaded: resolution uses ``local_files_only=True``, so a
    missing dataset raises instead of reaching the network.
    """

    def __init__(self, name: str, org: str = "BeIR") -> None:
        """Create a loader for the BEIR dataset ``name`` (e.g. ``"fiqa"``)."""
        self.name = name
        self.org = org

    def _snapshot(self, repo_id: str) -> Path:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(repo_id, repo_type="dataset", local_files_only=True))

    def load(
        self, split: str = "test", limit: int | None = None, corpus_limit: int | None = None
    ) -> RetrievalDataset:
        """Load ``split`` from the cache; see :func:`build_dataset` for the limits."""
        data_dir = self._snapshot(f"{self.org}/{self.name}")
        qrels_dir = self._snapshot(f"{self.org}/{self.name}-qrels")
        qrels_path = qrels_dir / f"{split}.tsv"
        if not qrels_path.is_file():
            available = sorted(p.stem for p in qrels_dir.glob("*.tsv"))
            raise ValueError(f"{self.name} has no split {split!r}; available: {available}")
        return load_beir_files(
            name=self.name,
            corpus_path=data_dir,
            queries_path=data_dir,
            qrels_path=qrels_path,
            split=split,
            limit=limit,
            corpus_limit=corpus_limit,
        )
