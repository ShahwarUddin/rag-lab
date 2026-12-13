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
        self._postings: dict[str, list[tuple[int, int]]] = {}
        lengths = np.zeros(len(self.chunks), dtype=np.float64)
        for i, chunk in enumerate(self.chunks):
            counts = Counter(tokenizer(chunk.text))
            lengths[i] = sum(counts.values())
            for term, tf in counts.items():
                self._postings.setdefault(term, []).append((i, tf))
        self._lengths = lengths
        self._avgdl = float(lengths.mean()) if len(lengths) and lengths.mean() > 0 else 1.0
        n = len(self.chunks)
        self._idf = {
            t: math.log(1.0 + (n - len(p) + 0.5) / (len(p) + 0.5))
            for t, p in self._postings.items()
        }

    def __len__(self) -> int:
        """Number of indexed chunks."""
        return len(self.chunks)

    def scores(self, query: str) -> np.ndarray:
        """BM25 score of every indexed chunk for ``query`` (zeros where no term matches)."""
        scores = np.zeros(len(self.chunks), dtype=np.float64)
        norm = self.k1 * (1.0 - self.b + self.b * self._lengths / self._avgdl)
        for term, qtf in Counter(self.tokenizer(query)).items():
            postings = self._postings.get(term)
            if not postings:
                continue
            idx = np.fromiter((p[0] for p in postings), dtype=np.int64, count=len(postings))
            tf = np.fromiter((p[1] for p in postings), dtype=np.float64, count=len(postings))
            scores[idx] += qtf * self._idf[term] * tf * (self.k1 + 1.0) / (tf + norm[idx])
        return scores

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        """Top ``k`` chunks with a positive score; ties break by index order."""
        check_k(k)
        scores = self.scores(query)
        candidates = np.flatnonzero(scores > 0)
        order = candidates[np.lexsort((candidates, -scores[candidates]))][:k]
        return [
            RetrievedChunk(chunk=self.chunks[i], score=float(scores[i]), rank=r)
            for r, i in enumerate(order, start=1)
        ]
