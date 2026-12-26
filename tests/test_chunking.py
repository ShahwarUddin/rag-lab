import pytest

from rag_lab.chunking import (
    FixedSizeChunker,
    RecursiveChunker,
    chunk_documents,
    get_chunker,
)
from rag_lab.models import Chunk, Document


def _doc(text: str, doc_id: str = "d") -> Document:
    return Document(id=doc_id, text=text)


def _texts(chunks: list[Chunk]) -> list[str]:
    return [c.text for c in chunks]


def _assert_offsets(doc: Document, chunks: list[Chunk]) -> None:
    for i, c in enumerate(chunks):
        assert c.position == i
        assert c.id == f"{doc.id}#{i}"
        s, e = int(c.metadata["start_char"]), int(c.metadata["end_char"])
        assert doc.text[s:e] == c.text


# --- fixed ------------------------------------------------------------------


def test_fixed_tokens_with_overlap() -> None:
    doc = _doc("one two three four five six seven")
    chunks = FixedSizeChunker(size=3, overlap=1, unit="tokens").chunk(doc)
    assert _texts(chunks) == ["one two three", "three four five", "five six seven"]
    _assert_offsets(doc, chunks)


def test_fixed_tokens_last_window_is_short_and_not_duplicated() -> None:
    doc = _doc("a b c d e")
    assert _texts(FixedSizeChunker(size=2, overlap=0).chunk(doc)) == ["a b", "c d", "e"]
    assert _texts(FixedSizeChunker(size=4, overlap=1).chunk(doc)) == ["a b c d", "d e"]


def test_fixed_chars() -> None:
    doc = _doc("abcdefghij")
    chunks = FixedSizeChunker(size=4, overlap=2, unit="chars").chunk(doc)
    assert _texts(chunks) == ["abcd", "cdef", "efgh", "ghij"]
    _assert_offsets(doc, chunks)


@pytest.mark.parametrize("unit", ["chars", "tokens"])
def test_fixed_empty_and_shorter_than_window(unit: str) -> None:
    chunker = FixedSizeChunker(size=100, overlap=10, unit=unit)  # type: ignore[arg-type]
    assert chunker.chunk(_doc("")) == []
    assert chunker.chunk(_doc("  \n\t ")) == []
    doc = _doc("  short text  ")
    chunks = chunker.chunk(doc)
    assert _texts(chunks) == ["short text"]
    _assert_offsets(doc, chunks)


def test_fixed_unicode_counts_code_points() -> None:
    doc = _doc("héllo wörld ✓ 日本語のテキスト")
    chunks = FixedSizeChunker(size=5, overlap=0, unit="chars").chunk(doc)
    assert "".join(_texts(chunks)).replace(" ", "") == doc.text.replace(" ", "")
    assert all(len(c.text) <= 5 for c in chunks)
    _assert_offsets(doc, chunks)


def test_fixed_rejects_bad_windows() -> None:
    for size, overlap in [(0, 0), (5, 5), (5, -1)]:
        with pytest.raises(ValueError):
            FixedSizeChunker(size=size, overlap=overlap)


# --- recursive --------------------------------------------------------------

TEXT = (
    "Paragraph one has two sentences. This is the second one.\n\n"
    "Paragraph two is short.\n\n"
    "Paragraph three is a much longer paragraph. It keeps going for a while. "
    "And then it ends here."
)


def test_recursive_keeps_short_text_whole() -> None:
    doc = _doc(TEXT)
    chunks = RecursiveChunker(size=1000, unit="chars").chunk(doc)
    assert _texts(chunks) == [TEXT]


def test_recursive_merges_paragraphs_and_splits_long_ones_at_sentences() -> None:
    doc = _doc(TEXT)
    chunks = RecursiveChunker(size=14, overlap=0, unit="tokens").chunk(doc)
    assert _texts(chunks) == [
        "Paragraph one has two sentences. This is the second one.\n\nParagraph two is short.",
        "Paragraph three is a much longer paragraph. It keeps going for a while.",
        "And then it ends here.",
    ]
    _assert_offsets(doc, chunks)


def test_recursive_falls_back_to_fixed_windows_for_long_sentences() -> None:
    doc = _doc("word " * 10 + "end.\n\nNext para.")
    chunks = RecursiveChunker(size=4, overlap=1, unit="tokens").chunk(doc)
    assert all(len(c.text.split()) <= 4 for c in chunks)
    assert chunks[0].text == "word word word word"
    assert chunks[-1].text.endswith("Next para.")
    _assert_offsets(doc, chunks)


def test_recursive_never_exceeds_size_in_chars() -> None:
    doc = _doc(TEXT * 3)
    chunks = RecursiveChunker(size=40, overlap=5, unit="chars").chunk(doc)
    assert chunks
    assert all(len(c.text) <= 40 for c in chunks)
    _assert_offsets(doc, chunks)


def test_recursive_sentence_rules() -> None:
    doc = _doc('He said "stop." Then left. Version 2.5 shipped. 日本語です。次の文です。')
    chunks = RecursiveChunker(size=20, overlap=0, unit="chars").chunk(doc)
    # "2.5" is not a boundary; the two CJK sentences fit together in 20 chars
    assert _texts(chunks) == [
        'He said "stop."',
        "Then left.",
        "Version 2.5 shipped.",
        "日本語です。次の文です。",
    ]
    _assert_offsets(doc, chunks)
    cjk = _doc("日本語です。次の文です。")
    assert _texts(RecursiveChunker(size=8, overlap=0, unit="chars").chunk(cjk)) == [
        "日本語です。",
        "次の文です。",
    ]


def test_recursive_empty() -> None:
    assert RecursiveChunker().chunk(_doc("")) == []
    assert RecursiveChunker().chunk(_doc("\n\n \n\n")) == []


# --- registry ---------------------------------------------------------------


def test_registry_and_chunk_documents() -> None:
    chunker = get_chunker("fixed", size=2, overlap=0)
    chunks = chunk_documents(chunker, [_doc("a b c", "x"), _doc("", "y"), _doc("d", "z")])
    assert [(c.doc_id, c.text) for c in chunks] == [("x", "a b"), ("x", "c"), ("z", "d")]
    assert isinstance(get_chunker("recursive"), RecursiveChunker)
    with pytest.raises(KeyError):
        get_chunker("no-such-chunker")
