import pytest

from rag_lab.chunking import SemanticChunker, chunk_documents, get_chunker
from rag_lab.embedding.hashing import HashingEmbedder
from rag_lab.models import Chunk, Document

# Two topics with disjoint vocabularies: the hashing embedder gives sentences of
# the same topic a positive cosine and sentences of different topics (almost) zero.
CATS = "Cats purr when cats rest. Cats rest and purr often. Purr, rest, cats."
STOCKS = "Stocks fell as markets slid. Markets slid and stocks fell. Stocks, markets."


def _doc(text: str, doc_id: str = "d") -> Document:
    return Document(id=doc_id, text=text)


def _texts(chunks: list[Chunk]) -> list[str]:
    return [c.text for c in chunks]


def _chunker(**params: int) -> SemanticChunker:
    defaults: dict[str, int] = {"size": 100, "overlap": 0, "min_size": 0, "percentile": 10}
    defaults.update(params)
    return SemanticChunker(embedder=HashingEmbedder(dim=1024), **defaults)  # type: ignore[arg-type]


def _assert_offsets(doc: Document, chunks: list[Chunk]) -> None:
    for i, c in enumerate(chunks):
        assert c.position == i
        assert c.id == f"{doc.id}#{i}"
        assert doc.text[int(c.metadata["start_char"]) : int(c.metadata["end_char"])] == c.text


def test_cuts_at_the_topic_shift() -> None:
    doc = _doc(f"{CATS} {STOCKS}")
    chunks = _chunker().chunk(doc)
    assert _texts(chunks) == [CATS, STOCKS]
    _assert_offsets(doc, chunks)


def test_percentile_zero_only_merges_up_to_size() -> None:
    doc = _doc(f"{CATS} {STOCKS}")
    assert _texts(_chunker(percentile=0).chunk(doc)) == [doc.text]


def test_size_caps_chunks_even_without_a_shift() -> None:
    doc = _doc(CATS)
    chunks = _chunker(size=10, percentile=0).chunk(doc)
    assert _texts(chunks) == [
        "Cats purr when cats rest. Cats rest and purr often.",
        "Purr, rest, cats.",
    ]
    _assert_offsets(doc, chunks)


def test_min_size_suppresses_a_cut_after_a_short_chunk() -> None:
    doc = _doc(f"Cats purr. {STOCKS}")
    assert _texts(_chunker(min_size=0).chunk(doc))[0] == "Cats purr."
    assert _texts(_chunker(min_size=3).chunk(doc)) == [doc.text]


def test_long_sentence_falls_back_to_fixed_windows() -> None:
    doc = _doc("one two three four five six seven")
    chunks = _chunker(size=3, overlap=1, percentile=0).chunk(doc)
    assert _texts(chunks) == ["one two three", "three four five", "five six seven"]
    _assert_offsets(doc, chunks)


def test_paragraphs_are_sentence_boundaries() -> None:
    doc = _doc(f"{CATS}\n\n{STOCKS}")
    assert _texts(_chunker().chunk(doc)) == [CATS, STOCKS]


def test_empty_and_whitespace_documents() -> None:
    assert _chunker().chunk(_doc("")) == []
    assert _chunker().chunk(_doc(" \n\n ")) == []
    assert _chunker().chunk_many([]) == []


def test_corpus_threshold_keeps_coherent_documents_whole() -> None:
    mixed = _doc(f"{CATS} {STOCKS}", "mixed")
    coherent = _doc(CATS, "coherent")
    # alone, the coherent document's weakest pair is its own 10th percentile and is cut
    assert len(_chunker().chunk(coherent)) > 1
    # over the corpus, only the cross-topic pair falls below the threshold
    chunks = chunk_documents(_chunker(), [mixed, coherent])
    assert [(c.doc_id, c.text) for c in chunks] == [
        ("mixed", CATS),
        ("mixed", STOCKS),
        ("coherent", CATS),
    ]


def test_registry_builds_the_embedder_by_name() -> None:
    chunker = get_chunker("semantic", embedder="hashing", size=100, overlap=0, min_size=0)
    assert isinstance(chunker, SemanticChunker)
    assert _texts(chunker.chunk(_doc(f"{CATS} {STOCKS}"))) == [CATS, STOCKS]


@pytest.mark.parametrize(
    "params",
    [
        {"size": 10, "min_size": 11},
        {"min_size": -1},
        {"percentile": 101},
        {"overlap": 10, "size": 10},
    ],
)
def test_rejects_bad_parameters(params: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        SemanticChunker(embedder="hashing", **params)  # type: ignore[arg-type]
