"""Retrieval datasets: BEIR from the offline Hugging Face cache plus a tiny synthetic set.

Configs name datasets by string; :func:`get_loader` maps a name to a loader.
"""

from __future__ import annotations

from rag_lab.datasets.base import DatasetLoader, RetrievalDataset
from rag_lab.datasets.beir import BeirLoader, load_beir_files
from rag_lab.datasets.synthetic import SyntheticLoader

BEIR_DATASETS: tuple[str, ...] = ("fiqa", "scifact")
"""BEIR datasets whose corpus and qrels are available in the local cache."""


def available_datasets() -> list[str]:
    """Names accepted by :func:`get_loader`."""
    return [*BEIR_DATASETS, SyntheticLoader.name]


def get_loader(name: str) -> DatasetLoader:
    """Return the loader registered under ``name``."""
    if name == SyntheticLoader.name:
        return SyntheticLoader()
    if name in BEIR_DATASETS:
        return BeirLoader(name)
    raise KeyError(f"unknown dataset {name!r}; available: {available_datasets()}")


def load_dataset(
    name: str, split: str = "test", limit: int | None = None, corpus_limit: int | None = None
) -> RetrievalDataset:
    """Load dataset ``name``; shorthand for ``get_loader(name).load(...)``."""
    return get_loader(name).load(split=split, limit=limit, corpus_limit=corpus_limit)


__all__ = [
    "BEIR_DATASETS",
    "BeirLoader",
    "DatasetLoader",
    "RetrievalDataset",
    "SyntheticLoader",
    "available_datasets",
    "get_loader",
    "load_beir_files",
    "load_dataset",
]
