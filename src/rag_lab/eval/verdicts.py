"""Score SciFact answers against the original claim labels.

Every answer becomes a verdict on the claim:

* an abstention, or an answer saying the passages neither support nor refute
  the claim (stance ``none``), is a ``NEI`` verdict;
* an answer saying the claim is supported (``support``) or refuted
  (``contradict``) is a ``SUPPORT`` or ``CONTRADICT`` verdict;
* ``mixed`` ("partially supported") and ``unclear`` answers have no verdict and
  count as wrong for every label.

The stance is read with a few rules on the first sentence that states one (the
answer prompts ask for the verdict first; see ``classify_stance``), checked by
hand on answers of the existing SciFact runs (``docs/results.md``).
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from rag_lab.datasets.scifact_claims import CLAIM_LABELS, ClaimLabel
from rag_lab.generate.prompt import remove_citations

Stance = Literal["support", "contradict", "mixed", "none", "unclear"]

_QUOTED = re.compile(r"[\"\u201c][^\"\u201d]*[\"\u201d]")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_NEG = r"(?:directly |explicitly |fully |clearly |specifically |entirely |conclusively )?"
_RULES: tuple[tuple[Stance, re.Pattern[str]], ...] = (
    (
        "mixed",
        re.compile(
            r"\b(?:partially|partly) (?:supported|refuted|contradicted|correct)\b"
            r"|\bboth supported and (?:refuted|contradicted)\b|\bmixed (?:evidence|support)\b",
            re.I,
        ),
    ),
    (
        "contradict",
        re.compile(r"\bnot supported,? but (?:rather )?(?:refuted|contradicted)\b", re.I),
    ),
    (
        "none",
        re.compile(
            rf"\bnot {_NEG}(?:supported|confirmed) (?:or|nor) (?:refuted|contradicted)\b"
            r"|\bneither supported nor (?:refuted|contradicted)\b"
            rf"|\b(?:do|does|did) not {_NEG}(?:support|state|address|mention|provide|show|"
            r"discuss|confirm|refute|contradict|indicate|establish)\b"
            rf"|\bnot {_NEG}supported\b|\binsufficient (?:evidence|information)\b",
            re.I,
        ),
    ),
    ("contradict", re.compile(r"\b(?:refut|contradict)(?:e|es|ed|s)?\b", re.I)),
    ("support", re.compile(r"\bsupport(?:s|ed)?\b", re.I)),
)


def classify_stance(text: str, claim: str = "") -> Stance:
    """The stance an answer takes on its claim, from the first sentence that states one.

    The claim's own words would trigger the rules ("... is not associated with
    ..."), so occurrences of ``claim`` and any double-quoted text are removed
    first. Within a sentence, ``mixed`` wins over a refusal to decide (``none``), which
    wins over ``contradict``, which wins over ``support``: "not directly supported
    or refuted" is ``none`` and "not supported but contradicted" is ``contradict``.
    """
    text = remove_citations(text)
    claim = claim.strip().rstrip(".")
    if claim:
        text = re.sub(re.escape(claim), "the claim", text, flags=re.I)
    text = _QUOTED.sub("the claim", text)
    for sentence in _SENTENCE_END.split(text.strip()):
        for stance, pattern in _RULES:
            if pattern.search(sentence):
                return stance
    return "unclear"


def predicted_label(abstained: bool, stance: Stance) -> ClaimLabel | None:
    """The verdict an answer gives; ``None`` for mixed and unclear answers."""
    if abstained or stance == "none":
        return "NEI"
    if stance == "support":
        return "SUPPORT"
    if stance == "contradict":
        return "CONTRADICT"
    return None


VerdictItem = tuple[ClaimLabel, bool, str, str]
"""``(label, abstained, answer text, claim)`` of one answer."""


class LabelRow(BaseModel):
    """How answers to the claims of one label were judged."""

    label: ClaimLabel
    claims: int
    abstained: int
    verdicts: dict[str, int]
    correct: int


class VerdictStats(BaseModel):
    """Verdict accuracy and abstention correctness of one pipeline."""

    claims: int
    rows: list[LabelRow]
    accuracy: float | None
    abstentions: int
    abstention_precision: float | None
    nei_recall: float | None
    no_verdict: int


def score_verdicts(items: Iterable[VerdictItem]) -> VerdictStats:
    """Score ``(label, abstained, answer text, claim)`` tuples of one pipeline.

    ``abstention_precision`` is the share of abstentions on ``NEI`` claims and
    ``nei_recall`` the share of ``NEI`` claims with a ``NEI`` verdict (abstention or
    stance ``none``).
    """
    counts = {label: {"claims": 0, "abstained": 0, "correct": 0} for label in CLAIM_LABELS}
    verdicts: dict[ClaimLabel, dict[str, int]] = {label: {} for label in CLAIM_LABELS}
    no_verdict = 0
    for label, abstained, text, claim in items:
        stance: Stance = "none" if abstained else classify_stance(text, claim)
        predicted = predicted_label(abstained, stance)
        key = "abstained" if abstained else (predicted or stance)
        verdicts[label][key] = verdicts[label].get(key, 0) + 1
        counts[label]["claims"] += 1
        counts[label]["abstained"] += abstained
        counts[label]["correct"] += predicted == label
        no_verdict += predicted is None
    total = sum(c["claims"] for c in counts.values())
    abstentions = sum(c["abstained"] for c in counts.values())
    nei = counts["NEI"]
    nei_verdicts = nei["correct"]
    return VerdictStats(
        claims=total,
        rows=[
            LabelRow(label=label, verdicts=verdicts[label], **counts[label])
            for label in CLAIM_LABELS
        ],
        accuracy=sum(c["correct"] for c in counts.values()) / total if total else None,
        abstentions=abstentions,
        abstention_precision=nei["abstained"] / abstentions if abstentions else None,
        nei_recall=nei_verdicts / nei["claims"] if nei["claims"] else None,
        no_verdict=no_verdict,
    )


def claim_of(question: str) -> str:
    """The claim inside a SciFact question template (the text after ``Claim:``), or ``""``."""
    _, sep, claim = question.rpartition("Claim:")
    return claim.strip() if sep else ""


def read_verdict_items(
    path: Path, labels: Mapping[str, ClaimLabel]
) -> tuple[dict[str, dict[str, VerdictItem]], int]:
    """Read a runner ``answers.jsonl`` as ``pipeline -> query id -> item``, in file order.

    Also returns the number of records whose query has no label (they are skipped).
    """
    items: dict[str, dict[str, VerdictItem]] = {}
    unlabelled = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            record = json.loads(line)
            query_id = str(record["query_id"])
            label = labels.get(query_id)
            if label is None:
                unlabelled += 1
                continue
            answer = record["answer"]
            items.setdefault(record["pipeline"], {})[query_id] = (
                label,
                bool(answer["abstained"]),
                answer["text"],
                claim_of(record["question"]),
            )
    return items, unlabelled


def per_claim_correct(items: Mapping[str, VerdictItem]) -> dict[str, float]:
    """``query id -> 1.0`` when the answer's verdict matches the label, else ``0.0``."""
    out: dict[str, float] = {}
    for query_id, (label, abstained, text, claim) in items.items():
        stance: Stance = "none" if abstained else classify_stance(text, claim)
        out[query_id] = float(predicted_label(abstained, stance) == label)
    return out


def _pct(part: int, whole: int) -> str:
    return f"{part / whole:.0%}" if whole else "-"


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def verdicts_markdown(stats: dict[str, VerdictStats]) -> list[str]:
    """Two markdown tables: abstention rate and accuracy per label, then the summary."""
    lines = [
        "| pipeline | claims (S/C/N) | abstained: SUPPORT | CONTRADICT | NEI "
        "| correct: SUPPORT | CONTRADICT | NEI |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in stats.items():
        rows = {r.label: r for r in s.rows}
        sizes = "/".join(str(rows[label].claims) for label in CLAIM_LABELS)
        abst = " | ".join(_pct(rows[lb].abstained, rows[lb].claims) for lb in CLAIM_LABELS)
        corr = " | ".join(_pct(rows[lb].correct, rows[lb].claims) for lb in CLAIM_LABELS)
        lines.append(f"| {name} | {sizes} | {abst} | {corr} |")
    lines += [
        "",
        "| pipeline | accuracy | abstentions | abstentions on NEI claims "
        "| NEI claims with a NEI verdict | no verdict |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, s in stats.items():
        lines.append(
            f"| {name} | {_fmt(s.accuracy)} | {s.abstentions} | {_fmt(s.abstention_precision)} "
            f"| {_fmt(s.nei_recall)} | {s.no_verdict} |"
        )
    return lines
