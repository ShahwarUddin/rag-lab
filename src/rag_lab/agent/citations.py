"""Remove citation markers from one sentence without breaking its grammar.

Answers cite passages in two ways. Most markers trail a claim ("rates rose [2]."),
and removing them only needs the space before them gone. But a marker can also be
a noun: "Passage [1] states ...", "According to [2], ...", "[1] and [3] show ...".
Removing such a marker naively leaves "Passage states" or "passages [1] and,".
:func:`edit_citations` rewrites those phrases:

- a list that keeps some markers is re-joined: "[1], [2], and [3]" -> "[1] and [3]";
- a plural noun left with one marker becomes singular and its verb agrees:
  "Passages [1] and [2] both show" -> "Passage [1] shows";
- a noun reference that loses every marker becomes "a passage" or "some passages":
  "According to Passage [1], X" -> "According to a passage, X".
"""

from __future__ import annotations

import re
from collections.abc import Set
from dataclasses import dataclass
from typing import Literal

from rag_lab.generate.prompt import CITATION_RE

_MARKER = CITATION_RE.pattern.replace("(", "(?:", 1)
_SEP = r"(?:\s*,\s*(?:and|or)\s+|\s+(?:and|or)\s+|\s*,\s*|\s*)"
_GROUP_RE = re.compile(rf"(\s*)({_MARKER}(?:{_SEP}{_MARKER})*)")
_SINGLE_MARKER_RE = re.compile(rf"(\s*){CITATION_RE.pattern}")
_HEAD_RE = re.compile(r"(?:\b(\w+)\s+)?\b([Pp]assages?)$")
_PREPOSITION_RE = re.compile(r"\b(?:to|in|from|by|see|with|of|on)$", re.IGNORECASE)
_AFTER_RE = re.compile(r"(\s+both\b)?(\s+(\w+))?")

# words before "passage(s)" that make the noun phrase stand without its markers
_DETERMINERS = frozenset(
    [
        "the",
        "these",
        "those",
        "this",
        "that",
        "both",
        "all",
        "each",
        "two",
        "three",
        "four",
        "five",
        "provided",
        "cited",
        "other",
        "retrieved",
        "given",
        "above",
    ]
)
_IRREGULAR_VERBS = {"are": "is", "were": "was", "have": "has", "do": "does"}
_REGULAR_VERBS = frozenset(
    [
        "show",
        "indicate",
        "suggest",
        "state",
        "report",
        "support",
        "describe",
        "mention",
        "demonstrate",
        "find",
        "note",
        "highlight",
        "confirm",
        "provide",
        "discuss",
        "address",
        "focus",
        "contradict",
        "refute",
        "examine",
        "present",
        "reveal",
        "explain",
        "imply",
        "point",
        "agree",
        "conclude",
        "say",
        "contain",
        "refer",
        "link",
    ]
)

Kind = Literal["trailing", "passage", "preposition", "start"]


@dataclass(frozen=True)
class _Group:
    """One run of citation markers in a sentence and how the sentence uses it."""

    start: int  # offset of the leading whitespace
    end: int
    kind: Kind
    head_start: int  # offset of "passage(s)" for kind "passage", else ``start``
    plural_head: bool


def _singular_verb(word: str) -> str | None:
    """Third-person singular of a plural verb from the small known list, else ``None``."""
    low = word.lower()
    if low in _IRREGULAR_VERBS:
        out = _IRREGULAR_VERBS[low]
    elif low in _REGULAR_VERBS:
        if low.endswith(("s", "sh", "ch", "x", "z")):
            out = low + "es"
        elif low.endswith("y") and low[-2:-1] not in set("aeiou"):
            out = low[:-1] + "ies"
        else:
            out = low + "s"
    else:
        return None
    return out.capitalize() if word[:1].isupper() else out


def _classify(sentence: str, match: re.Match[str]) -> _Group:
    before = sentence[: match.start()]
    head = _HEAD_RE.search(before)
    if head:
        determiner = (head.group(1) or "").lower()
        if determiner in _DETERMINERS:
            kind: Kind = "trailing"  # "the passages [1]" reads fine without the marker
        else:
            kind = "passage"
        plural = head.group(2).lower() == "passages"
        return _Group(match.start(), match.end(), kind, head.start(2), plural)
    if _PREPOSITION_RE.search(before):
        kind = "preposition"
    elif not before.strip():
        kind = "start"
    else:
        kind = "trailing"
    return _Group(match.start(), match.end(), kind, match.start(), False)


def _edit_adjacent(text: str, bad: Set[int]) -> str:
    """Drop ``bad`` numbers from markers that touch ("[1][2]", "[1, 2]"), keeping spacing.

    A marker that loses all its numbers disappears together with the space before
    it; a removed marker right before a kept one passes on its space:
    "it [1][2]" -> "it [2]".
    """
    out: list[str] = []
    pos, carry = 0, ""
    for m in _SINGLE_MARKER_RE.finditer(text):
        if m.start() > pos:
            out.append(text[pos : m.start()])
            carry = ""
        space = m.group(1)
        kept = [n.strip() for n in m.group(2).split(",") if int(n) not in bad]
        if kept:
            body = m.group(0)[len(space) :]
            out.append(f"{space or carry}{body[0]}{', '.join(kept)}{body[-1]}")
            carry = ""
        else:
            carry = carry or space
        pos = m.end()
    out.append(text[pos:])
    return "".join(out)


def _join(markers: list[str], conjunction: str | None, oxford: bool) -> str:
    """Markers as a list: "[1] and [3]", "[1], [2], and [3]", or "[1], [3]" without a word."""
    if conjunction is None:
        return ", ".join(markers)
    if len(markers) <= 2:
        return f" {conjunction} ".join(markers)
    comma = "," if oxford else ""
    return f"{', '.join(markers[:-1])}{comma} {conjunction} {markers[-1]}"


def edit_citations(sentence: str, bad: Set[int]) -> str:
    """Remove the passage numbers ``bad`` from every citation marker in ``sentence``.

    Markers that trail a claim are removed with the space before them. Markers used
    as nouns are rewritten so the sentence still reads (see the module docstring).
    Markers that cite none of ``bad`` are left untouched.
    """
    for match in reversed(list(_GROUP_RE.finditer(sentence))):
        items = list(CITATION_RE.finditer(match.group(2)))
        numbers = [[n.strip() for n in m.group(1).split(",")] for m in items]
        n_before = sum(len(ns) for ns in numbers)
        kept_numbers = [[n for n in ns if int(n) not in bad] for ns in numbers]
        n_kept = sum(len(ns) for ns in kept_numbers)
        if n_kept == n_before:
            continue
        group = _classify(sentence, match)
        between = match.group(2)[items[0].end() : items[-1].start()]
        words = re.findall(r"\b(and|or)\b", between)
        if not words and "," not in between:
            rendered = _edit_adjacent(match.group(0), bad)
        elif n_kept:
            markers = [
                f"{m.group(0)[0]}{', '.join(ns)}{m.group(0)[-1]}"
                for m, ns in zip(items, kept_numbers, strict=True)
                if ns
            ]
            conjunction = words[-1] if words else None
            rendered = match.group(1) + _join(markers, conjunction, "," in between)
        else:
            rendered = ""

        start, end = group.start, group.end
        after = sentence[end:]
        singular = n_kept == 1 and (n_before > 1 or group.plural_head)
        if group.kind != "trailing" and n_kept == 0:
            plural = n_before > 1 or group.plural_head
            phrase = "some passages" if plural else "a passage"
            if group.kind == "passage":
                start = group.head_start
                at_start = not sentence[:start].strip()
                rendered = phrase.capitalize() if at_start else phrase
            elif group.kind == "start":
                rendered = match.group(1) + phrase.capitalize()
            else:
                rendered = match.group(1) + phrase
            singular = not plural
        elif group.kind == "passage" and singular and group.plural_head:
            head = sentence[group.head_start : group.start]
            start = group.head_start
            rendered = head[:-1] + rendered  # "passages" -> "passage"

        if group.kind != "trailing" and (singular or n_kept == 0):
            tail = _AFTER_RE.match(after)
            assert tail is not None  # the pattern can match the empty string
            if tail.group(1):  # "both" no longer fits one passage or an unnamed set
                after = after[len(tail.group(1)) :]
            verb = tail.group(3)
            if singular and group.kind in ("passage", "start") and verb:
                new = _singular_verb(verb)
                if new is not None:
                    offset = after.index(verb)
                    after = after[:offset] + new + after[offset + len(verb) :]
        sentence = sentence[:start] + rendered + after
    return sentence
