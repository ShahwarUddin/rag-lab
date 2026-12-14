"""Dense retrieval: an embedder plus a :class:`DenseIndex`, behind the ``Retriever`` API."""

from __future__ import annotations

from collections.abc import Sequence

from rag_lab.embedding.base import Embedder, Vectors
from rag_lab.index.base import check_k
from rag_lab.index.dense import DenseIndex
from rag_lab.models import Chunk, RetrievedChunk


class DenseRetriever:
    """Embeds the query and searches a :class:`DenseIndex` by cosine similarity.

    Query vectors are memoised per instance, and :meth:`prepare` embeds many
    queries in one batch, so an evaluation loop (or a hybrid retriever calling
    ``search`` once per query) does not pay a model call per query.
    """

    def __init__(self, embedder: Embedder, index: DenseIndex) -> None:
        """Search ``index`` with query vectors from ``embedder`` (dimensions must match)."""
        if embedder.dim != index.dim:
            raise ValueError(f"embedder dim {embedder.dim} != index dim {index.dim}")
        model = index.metadata.get("embedder")
        if model is not None and model != embedder.cache_key:
            raise ValueError(f"index was built with {model!r}, not {embedder.cache_key!r}")
        self.embedder = embedder
        self.index = index
        self._query_vectors: dict[str, Vectors] = {}

    @classmethod
    def build(cls, embedder: Embedder, chunks: Sequence[Chunk]) -> DenseRetriever:
        """Embed ``chunks`` as documents and index them."""
        index = DenseIndex(embedder.dim, metadata={"embedder": embedder.cache_key})
        if chunks:
            index.add(chunks, embedder.embed_documents([c.text for c in chunks]))
        return cls(embedder, index)

    def prepare(self, queries: Sequence[str]) -> None:
        """Embed ``queries`` in one batch so later :meth:`search` calls reuse the vectors."""
        todo = list(dict.fromkeys(q for q in queries if q not in self._query_vectors))
        if not todo:
            return
        vectors = self.embedder.embed_queries(todo)
        for text, vec in zip(todo, vectors, strict=True):
            self._query_vectors[text] = vec

    def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
        """Top ``k`` chunks by cosine similarity to the embedded ``query``."""
        check_k(k)
        if query not in self._query_vectors:
            self.prepare([query])
        return self.index.search_vector(self._query_vectors[query], k)
