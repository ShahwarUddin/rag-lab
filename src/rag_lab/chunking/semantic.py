"""Semantic chunking: cut where neighbouring sentences stop being similar.

Every document is split into sentences (paragraphs first, then the sentence
rule of :mod:`rag_lab.chunking.recursive`; a sentence longer than ``size``
falls back to fixed windows). The sentences are embedded, and the cosine
similarity of every adjacent pair is a candidate cut. A pair is a *breakpoint*
when its similarity is at or below the ``percentile``-th percentile of all
adjacent similarities in the batch being chunked, so the threshold adapts to the
embedder: ``percentile=10`` cuts the 10% least similar sentence pairs of the
corpus. Sentences are then merged greedily: a new chunk starts at a breakpoint
once the current chunk holds at least ``min_size`` units, and always when the
next sentence would push the chunk past ``size`` units.

Because the threshold is computed over the whole batch, :meth:`SemanticChunker.chunk_many`
(which :func:`rag_lab.chunking.chunk_documents` uses) chunks a corpus differently
from calling :meth:`SemanticChunker.chunk` one document at a time; the latter
uses the document's own pairs, as most semantic chunkers do.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from rag_lab.chunking.base import Span, Unit, check_window, fixed_spans, make_chunks, span_length
from rag_lab.chunking.recursive import PARAGRAPH, SENTENCE, split_span
from rag_lab.embedding.base import Embedder, l2_normalize
from rag_lab.models import Chunk, Document


class SemanticChunker:
    """Merges sentences into chunks of at most ``size`` units, cutting at topic shifts.

    ``embedder`` is either an :class:`~rag_lab.embedding.base.Embedder` or a name
    for :func:`rag_lab.embedding.get_embedder`, built on first use with
    ``batch_size`` and an optional embedding ``cache_dir``. ``overlap`` only
    applies to the fixed-window fallback for over-long sentences.
    """

    def __init__(
        self,
        size: int = 256,
        overlap: int = 32,
        unit: Unit = "tokens",
        min_size: int = 32,
        percentile: int = 10,
        embedder: Embedder | str = "bge-m3",
        batch_size: int = 64,
        cache_dir: str | None = None,
    ) -> None:
        """Configure the chunk bounds, the breakpoint percentile and the sentence embedder."""
        check_window(size, overlap)
        if not 0 <= min_size <= size:
            raise ValueError(f"min_size must be in [0, size], got {min_size} for size {size}")
        if not 0 <= percentile <= 100:
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")
        self.size = size
        self.overlap = overlap
        self.unit: Unit = unit
        self.min_size = min_size
        self.percentile = percentile
        self._embedder_spec = embedder
        self._embedder: Embedder | None = None if isinstance(embedder, str) else embedder
        self.batch_size = batch_size
        self.cache_dir = cache_dir

    def _get_embedder(self) -> Embedder:
        if self._embedder is None:
            from rag_lab.embedding import get_embedder

            assert isinstance(self._embedder_spec, str)
            cache = Path(self.cache_dir) if self.cache_dir else None
            params = {} if self._embedder_spec == "hashing" else {"batch_size": self.batch_size}
            self._embedder = get_embedder(self._embedder_spec, cache, **params)
        return self._embedder

    def sentences(self, text: str) -> list[Span]:
        """Sentence spans of ``text``; sentences longer than ``size`` become fixed windows."""
        out: list[Span] = []
        for paragraph in split_span(text, (0, len(text)), PARAGRAPH):
            for sentence in split_span(text, paragraph, SENTENCE):
                if not text[sentence[0] : sentence[1]].strip():
                    continue
                if span_length(text, sentence, self.unit) <= self.size:
                    out.append(sentence)
                else:
                    out.extend(fixed_spans(text, sentence, self.size, self.overlap, self.unit))
        return out

    def _merge(self, text: str, spans: list[Span], breaks: Sequence[bool]) -> list[Span]:
        """Merge ``spans``; ``breaks[i]`` says whether a topic shift precedes ``spans[i + 1]``."""
        merged: list[Span] = []
        for i, span in enumerate(spans):
            if merged:
                current = merged[-1]
                candidate = (current[0], span[1])
                shift = breaks[i - 1] and span_length(text, current, self.unit) >= self.min_size
                if not shift and span_length(text, candidate, self.unit) <= self.size:
                    merged[-1] = candidate
                    continue
            merged.append(span)
        return merged

    def chunk_many(self, documents: Sequence[Document]) -> list[Chunk]:
        """Chunk ``documents`` with one breakpoint threshold computed over all of them."""
        spans = [self.sentences(d.text) for d in documents]
        texts = [
            d.text[s:e] for d, doc_spans in zip(documents, spans, strict=True) for s, e in doc_spans
        ]
        sims: list[np.ndarray] = []
        if texts:
            vectors = l2_normalize(self._get_embedder().embed_documents(texts))
            offset = 0
            for doc_spans in spans:
                v = vectors[offset : offset + len(doc_spans)]
                sims.append(np.einsum("ij,ij->i", v[:-1], v[1:]))
                offset += len(doc_spans)
        else:
            sims = [np.zeros(0, dtype=np.float32) for _ in documents]
        pooled = np.concatenate(sims) if sims else np.zeros(0, dtype=np.float32)
        threshold = float(np.percentile(pooled, self.percentile)) if pooled.size else 0.0
        chunks: list[Chunk] = []
        for doc, doc_spans, doc_sims in zip(documents, spans, sims, strict=True):
            breaks = [bool(s <= threshold) for s in doc_sims] if self.percentile > 0 else []
            breaks += [False] * (len(doc_spans) - 1 - len(breaks))
            chunks.extend(make_chunks(doc, self._merge(doc.text, doc_spans, breaks)))
        return chunks

    def chunk(self, document: Document) -> list[Chunk]:
        """Chunk one document, with the threshold taken from its own sentence pairs."""
        return self.chunk_many([document])
