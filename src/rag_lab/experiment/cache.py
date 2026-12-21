"""A small content-addressed JSON cache for expensive calls (answers, judgements)."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any


def cache_key(obj: Any) -> str:
    """SHA-256 of the canonical JSON of ``obj`` (sorted keys, no whitespace)."""
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


class JsonCache:
    """Stores one JSON value per key under ``directory/<kind>/<k[:2]>/<k>.json``.

    Writes go through a temporary file and an atomic rename, so concurrent
    workers and interrupted runs never leave a half-written entry. A cache with
    ``directory=None`` stores nothing.
    """

    def __init__(self, directory: Path | None) -> None:
        """Create a cache rooted at ``directory`` (``None`` disables it)."""
        self.directory = directory

    def _path(self, kind: str, key: str) -> Path | None:
        if self.directory is None:
            return None
        return self.directory / kind / key[:2] / f"{key}.json"

    def get(self, kind: str, key: str) -> Any | None:
        """The value stored for ``key``, or ``None``."""
        path = self._path(kind, key)
        if path is None or not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, kind: str, key: str, value: Any) -> None:
        """Store ``value`` (JSON-serialisable) for ``key``."""
        path = self._path(kind, key)
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
