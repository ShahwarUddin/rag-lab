"""A small Okapi BM25 index over chunks, with no dependencies beyond numpy.

Scoring follows the Lucene variant used by most BEIR BM25 baselines:
``idf = ln(1 + (N - df + 0.5) / (df + 0.5))``, which is always positive, and
``tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))`` per query term.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

from rag_lab.index.base import check_k
from rag_lab.models import Chunk, RetrievedChunk

_TOKEN = re.compile(r"\w+", re.UNICODE)


def simple_tokenize(text: str) -> list[str]:
    """Lower-case and split on runs of Unicode word characters."""
    return _TOKEN.findall(text.lower())


class BM25Index:
    """In-memory BM25 over a fixed list of chunks."""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        k1: float = 0.9,
        b: float = 0.4,
        tokenizer: Callable[[str], list[str]] = simple_tokenize,
    ) -> None:
        """Index ``chunks``; ``k1``/``b`` default to the Anserini BEIR settings."""
        if k1 < 0 or not 0 <= b <= 1:
            raise ValueError("BM25 needs k1 >= 0 and 0 <= b <= 1")
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.tokenizer = tokenizer
        vocab: dict[str, int] = {}
        term_ids: list[int] = []
        doc_ids: list[int] = []
        freqs: list[int] = []
        lengths = np.zeros(len(self.chunks), dtype=np.float64)
        for i, chunk in enumerate(self.chunks):
            counts = Counter(tokenizer(chunk.text))
            lengths[i] = sum(counts.values())
            for term, tf in counts.items():
                term_ids.append(vocab.setdefault(term, len(vocab)))
                doc_ids.append(i)
                freqs.append(tf)
        self._lengths = lengths
        self._avgdl = float(lengths.mean()) if len(lengths) and lengths.mean() > 0 else 1.0
        # Postings are stored as numpy arrays per term (doc indices ascending),
        # built with one stable sort, so a query only does vectorised arithmetic.
        tids = np.asarray(term_ids, dtype=np.int64)
        order = np.argsort(tids, kind="stable")
        df = np.bincount(tids, minlength=len(vocab))
        bounds = np.cumsum(df)[:-1]
        doc_split = np.split(np.asarray(doc_ids, dtype=np.int64)[order], bounds)
        tf_split = np.split(np.asarray(freqs, dtype=np.float64)[order], bounds)
        n = len(self.chunks)
        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._idf: dict[str, float] = {}
        for term, tid in vocab.items():
            self._postings[term] = (doc_split[tid], tf_split[tid])
            self._idf[term] = math.log(1.0 + (n - df[tid] + 0.5) / (df[tid] + 0.5))
        self._norm = self.k1 * (1.0 - self.b + self.b * self._lengths / self._avgdl)

    def __len__(self) -> int:
        """Number of indexed chunks."""
        return len(self.chunks)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every indexed chunk for ``query`` (zeros where no term matches)."""
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        for term, qtf in Counter(self.tokenizer(query)).items():
            posting = self._postings.get(term)
            if posting is None:
                continue
            idx, tf = posting
            scores[idx] += qtf * self._idf[term] * tf * (self.k1 + 1.0) / (tf + self._norm[idx])
        return scores

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        """Top ``k`` chunks with a positive score; ties break by index order."""
        check_k(k)
        scores = self.scores(query)
        candidates = np.flatnonzero(scores > 0)
        if len(candidates) > k:
            # Keep every candidate scoring at least the k-th best, so ties at the
            # cut-off are still broken by index order in the exact sort below.
            kth = np.partition(scores[candidates], len(candidates) - k)[len(candidates) - k]
            candidates = candidates[scores[candidates] >= kth]
        order = candidates[np.lexsort((candidates, -scores[candidates]))][:k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), rank=r)
            for r, i in enumerate(order, start=1)
        ]
