"""Fixed-size windows over characters or whitespace tokens, with overlap."""

from __future__ import annotations

from rag_lab.chunking.base import Unit, check_window, fixed_spans, make_chunks
from rag_lab.models import Chunk, Document


class FixedSizeChunker:
    """Slides a window of ``size`` units forward by ``size - overlap`` units.

    With ``unit="tokens"`` windows hold ``size`` whitespace-separated tokens and
    never cut a word; with ``unit="chars"`` they hold ``size`` characters
    (counted as Unicode code points). A text shorter than the window yields a
    single chunk; an empty or whitespace-only text yields none.
    """

    def __init__(self, size: int = 256, overlap: int = 32, unit: Unit = "tokens") -> None:
        """Configure the window ``size`` and ``overlap``, both measured in ``unit``."""
        check_window(size, overlap)
        self.size = size
        self.overlap = overlap
        self.unit: Unit = unit

    def chunk(self, document: Document) -> list[Chunk]:
        """Split ``document`` into overlapping fixed-size chunks."""
        spans = fixed_spans(
            document.text, (0, len(document.text)), self.size, self.overlap, self.unit
        )
        return make_chunks(document, spans)
