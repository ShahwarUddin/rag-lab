"""Structure-aware chunking: paragraphs, then sentences, then fixed windows."""

from __future__ import annotations

import re

from rag_lab.chunking.base import Span, Unit, check_window, fixed_spans, make_chunks, span_length
from rag_lab.models import Chunk, Document

PARAGRAPH = re.compile(r"\n\s*\n")
# A sentence ends at . ! ? or the ellipsis (u2026), optionally followed by one
# closing quote or bracket (including u201d, u2019), and then whitespace, so
# "2.5" is not a boundary. CJK full stops (u3002, uff01, uff1f) end a sentence
# even without a following space. Lookbehinds keep the punctuation in the chunk.
_END = r"[.!?\u2026]"
_CLOSE = r"[\"')\]\u201d\u2019]"
_CJK_END = r"[\u3002\uff01\uff1f]"
SENTENCE = re.compile(rf"(?<={_END})\s+|(?<={_END}{_CLOSE})\s+|(?<={_CJK_END})\s*")


def split_span(text: str, span: Span, separator: re.Pattern[str]) -> list[Span]:
    """Split ``span`` at ``separator`` matches, dropping the separators."""
    start, end = span
    out: list[Span] = []
    for m in separator.finditer(text, start, end):
        if m.start() > start:
            out.append((start, m.start()))
        start = m.end()
    if end > start:
        out.append((start, end))
    return out


class RecursiveChunker:
    """Keeps paragraphs and sentences whole whenever they fit in ``size`` units.

    A text is split into paragraphs (blank lines). A paragraph that is too long
    is split into sentences, and a sentence that is still too long falls back
    to fixed windows with ``overlap``. Neighbouring pieces are then merged
    greedily while the merged span fits in ``size`` units, so chunks are as
    large as allowed without crossing a split point mid-sentence. Overlap is
    only used by the fixed fallback; whole sentences and paragraphs are not
    repeated across chunks.
    """

    def __init__(self, size: int = 256, overlap: int = 32, unit: Unit = "tokens") -> None:
        """Configure the maximum chunk ``size`` and fallback ``overlap`` in ``unit``."""
        check_window(size, overlap)
        self.size = size
        self.overlap = overlap
        self.unit: Unit = unit

    def _pieces(self, text: str, span: Span, level: int) -> list[Span]:
        if span_length(text, span, self.unit) <= self.size:
            return [span]
        separators = (PARAGRAPH, SENTENCE)
        if level < len(separators):
            parts = split_span(text, span, separators[level])
            if len(parts) == 1:
                return self._pieces(text, parts[0], level + 1)
            return [p for part in parts for p in self._pieces(text, part, level + 1)]
        return fixed_spans(text, span, self.size, self.overlap, self.unit)

    def _merge(self, text: str, pieces: list[Span]) -> list[Span]:
        merged: list[Span] = []
        for piece in pieces:
            if merged:
                candidate = (merged[-1][0], piece[1])
                if span_length(text, candidate, self.unit) <= self.size:
                    merged[-1] = candidate
                    continue
            merged.append(piece)
        return merged

    def chunk(self, document: Document) -> list[Chunk]:
        """Split ``document`` along its paragraph and sentence structure."""
        text = document.text
        if not text.strip():
            return []
        pieces = [p for p in self._pieces(text, (0, len(text)), 0) if text[p[0] : p[1]].strip()]
        return make_chunks(document, self._merge(text, pieces))
