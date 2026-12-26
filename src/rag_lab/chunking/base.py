"""The chunker protocol and the span helpers shared by the implementations.

Chunkers work on character spans of the original text, so every chunk is an
exact slice ``document.text[start_char:end_char]``; the offsets are stored in
the chunk metadata for citation highlighting later on.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Literal, Protocol

from rag_lab.models import Chunk, Document

Unit = Literal["chars", "tokens"]
Span = tuple[int, int]

_TOKEN = re.compile(r"\S+")


class Chunker(Protocol):
    """Splits a document into retrievable chunks."""

    def chunk(self, document: Document) -> list[Chunk]:
        """Return the chunks of ``document`` in reading order, positions from 0."""
        ...


def chunk_documents(chunker: Chunker, documents: Iterable[Document]) -> list[Chunk]:
    """Chunk every document and concatenate the results.

    Chunkers with a ``chunk_many`` method (the semantic chunker, which embeds
    sentences in batches and sets one threshold for the whole corpus) get all
    documents in one call.
    """
    chunk_many = getattr(chunker, "chunk_many", None)
    if callable(chunk_many):
        chunks: list[Chunk] = chunk_many(list(documents))
        return chunks
    return [c for doc in documents for c in chunker.chunk(doc)]


def check_window(size: int, overlap: int) -> None:
    """Validate a window size and overlap."""
    if size < 1:
        raise ValueError(f"size must be >= 1, got {size}")
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be in [0, size), got {overlap} for size {size}")


def token_spans(text: str, start: int = 0, end: int | None = None) -> list[Span]:
    """Character spans of whitespace-separated tokens within ``text[start:end]``."""
    end = len(text) if end is None else end
    return [(m.start(), m.end()) for m in _TOKEN.finditer(text, start, end)]


def span_length(text: str, span: Span, unit: Unit) -> int:
    """Length of ``span`` in characters or whitespace tokens."""
    if unit == "chars":
        return span[1] - span[0]
    return len(token_spans(text, *span))


def fixed_spans(text: str, span: Span, size: int, overlap: int, unit: Unit) -> list[Span]:
    """Cut ``span`` into windows of ``size`` units that overlap by ``overlap`` units."""
    start, end = span
    step = size - overlap
    out: list[Span] = []
    if unit == "chars":
        for s in range(start, end, step):
            out.append((s, min(s + size, end)))
            if s + size >= end:
                break
    else:
        tokens = token_spans(text, start, end)
        for i in range(0, len(tokens), step):
            window = tokens[i : i + size]
            out.append((window[0][0], window[-1][1]))
            if i + size >= len(tokens):
                break
    return out


def make_chunks(document: Document, spans: Iterable[Span]) -> list[Chunk]:
    """Turn spans into chunks, dropping whitespace-only ones and trimming the edges."""
    chunks: list[Chunk] = []
    text = document.text
    for start, end in spans:
        piece = text[start:end]
        stripped = piece.strip()
        if not stripped:
            continue
        lead = len(piece) - len(piece.lstrip())
        s, e = start + lead, start + lead + len(stripped)
        chunks.append(
            Chunk(
                id=f"{document.id}#{len(chunks)}",
                doc_id=document.id,
                text=stripped,
                position=len(chunks),
                metadata={"start_char": s, "end_char": e},
            )
        )
    return chunks
