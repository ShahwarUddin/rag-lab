import pytest
from pydantic import ValidationError

from rag_lab.models import Chunk, Document, Query, RetrievedChunk


def test_document_defaults() -> None:
    doc = Document(id="d1", text="hello")
    assert doc.title is None
    assert doc.metadata == {}


def test_chunk_position_must_be_non_negative() -> None:
    with pytest.raises(ValidationError):
        Chunk(id="c1", doc_id="d1", text="x", position=-1)


def test_query_qrels_are_graded() -> None:
    q = Query(id="q1", text="what?", relevant_doc_ids={"d1": 2})
    assert q.relevant_doc_ids["d1"] == 2


def test_retrieved_chunk_rank_starts_at_one() -> None:
    chunk = Chunk(id="c1", doc_id="d1", text="x", position=0)
    with pytest.raises(ValidationError):
        RetrievedChunk(chunk=chunk, score=0.5, rank=0)
