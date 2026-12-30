"""Original SciFact claim labels (SUPPORT / CONTRADICT / NOT ENOUGH INFO).

BEIR's SciFact keeps every original claim as a query but drops the labels, so a
"not enough info" claim, where abstaining is the correct answer, looks like any
other. The labels come from ``allenai/scifact``; it is a script dataset, so the
parquet conversion (``refs/convert/parquet``) is read from the offline cache.
BEIR ``train`` queries are the original training claims and BEIR ``test`` queries
are the original *validation* claims (the original test claims are unlabelled);
claim ids equal BEIR query ids.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pyarrow.parquet as pq

ClaimLabel = Literal["SUPPORT", "CONTRADICT", "NEI"]
CLAIM_LABELS: tuple[ClaimLabel, ...] = ("SUPPORT", "CONTRADICT", "NEI")
_BY_NAME: dict[str, ClaimLabel] = {label: label for label in CLAIM_LABELS}
_SPLITS = {"train": "train", "test": "validation"}


def read_claim_labels(path: Path) -> dict[str, ClaimLabel]:
    """Read ``claim id -> label`` from an ``allenai/scifact`` claims parquet file.

    The file has one row per (claim, evidence document); a claim without evidence
    has an empty ``evidence_label`` and is ``NEI``. A claim whose documents
    disagree (none do in the released splits) is left out.
    """
    table = pq.read_table(path, columns=["id", "evidence_label"]).to_pydict()
    seen: dict[str, set[str]] = {}
    for claim_id, label in zip(table["id"], table["evidence_label"], strict=True):
        seen.setdefault(str(claim_id), set()).add(label or "NEI")
    labels: dict[str, ClaimLabel] = {}
    for claim_id, found in seen.items():
        if len(found) != 1:
            continue
        (label,) = found
        if label not in _BY_NAME:
            raise ValueError(f"unknown SciFact label {label!r} for claim {claim_id}")
        labels[claim_id] = _BY_NAME[label]
    return labels


def load_claim_labels(split: str) -> dict[str, ClaimLabel]:
    """Labels of the claims behind BEIR SciFact ``split`` (``train`` or ``test``)."""
    if split not in _SPLITS:
        raise ValueError(f"SciFact labels exist for the BEIR splits train and test, not {split!r}")
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        "allenai/scifact",
        repo_type="dataset",
        revision="refs/convert/parquet",
        local_files_only=True,
    )
    return read_claim_labels(Path(root) / "claims" / _SPLITS[split] / "0000.parquet")
