"""The answer prompt, context formatting and citation parsing shared by all generators.

Prompts are plain text files under ``prompts/`` named ``<name>_<version>.txt``; a
change to the wording gets a new version so old runs stay comparable.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cache
from importlib import resources
from typing import Literal

from rag_lab.models import Chunk

DEFAULT_PROMPT_VERSION = "v1"
ABSTAIN_TEXT = "I don't know based on the provided context."

# [3] or [1, 4] or [1,4]; ranges and other bracketed text are ignored. gpt-oss models
# often cite with lenticular brackets (U+3010/U+3011) instead, and some models use
# fullwidth square brackets (U+FF3B/U+FF3D); both are accepted.
_OPEN = re.escape("[" + chr(0x3010) + chr(0xFF3B))
_CLOSE = re.escape("]" + chr(0x3011) + chr(0xFF3D))
CITATION_RE = re.compile(rf"[{_OPEN}](\d+(?:\s*,\s*\d+)*)[{_CLOSE}]")
_THINK_RE = re.compile(r"<think>.*?(?:</think>|\Z)", re.DOTALL)


@cache
def load_system_prompt(version: str = DEFAULT_PROMPT_VERSION) -> str:
    """Return the text of the answer prompt ``version`` (for example ``"v1"``)."""
    if not re.fullmatch(r"v\d+", version):
        raise ValueError(f"prompt version must look like 'v1', got {version!r}")
    path = resources.files("rag_lab.generate").joinpath("prompts", f"answer_{version}.txt")
    if not path.is_file():
        raise ValueError(f"unknown prompt version {version!r}")
    return path.read_text(encoding="utf-8").strip()


def format_context(contexts: Sequence[Chunk], max_chars: int | None = None) -> str:
    """Number the passages ``[1]``, ``[2]``, ... in order, each truncated to ``max_chars``."""
    if max_chars is not None and max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    blocks = []
    for i, chunk in enumerate(contexts, start=1):
        text = " ".join(chunk.text.split())
        if max_chars is not None and len(text) > max_chars:
            text = text[:max_chars].rstrip() + " ..."
        blocks.append(f"[{i}] {text}")
    return "\n\n".join(blocks)


def build_messages(
    question: str,
    contexts: Sequence[Chunk],
    version: str = DEFAULT_PROMPT_VERSION,
    max_chars: int | None = None,
) -> list[dict[str, str]]:
    """Chat messages for ``question``: the versioned system prompt plus context and question."""
    context = format_context(contexts, max_chars) if contexts else "(no passages)"
    user = f"Context passages:\n\n{context}\n\nQuestion: {question.strip()}"
    return [
        {"role": "system", "content": load_system_prompt(version)},
        {"role": "user", "content": user},
    ]


def strip_reasoning(text: str) -> str:
    """Remove ``<think>...</think>`` blocks some open models put before the answer."""
    return _THINK_RE.sub("", text).strip()


def parse_citations(text: str, n_contexts: int) -> tuple[list[int], list[int]]:
    """Return ``(valid, invalid)`` citation numbers in order of first appearance.

    ``valid`` holds 1-based passage numbers in ``1..n_contexts``; ``invalid``
    holds numbers outside that range (hallucinated citations). Both are de-duplicated.
    """
    valid: list[int] = []
    invalid: list[int] = []
    for match in CITATION_RE.finditer(text):
        for part in match.group(1).split(","):
            number = int(part)
            target = valid if 1 <= number <= n_contexts else invalid
            if number not in target:
                target.append(number)
    return valid, invalid


def remove_citations(text: str) -> str:
    """Replace every citation marker that :func:`parse_citations` reads with a space."""
    return CITATION_RE.sub(" ", text)


AbstentionKind = Literal["answer", "bare", "explained", "answered"]

# What follows the fixed sentence decides whether the answer really abstains. The
# patterns were fitted on 230 hand-labelled continuations from SciFact and FiQA runs
# (``tests/fixtures/abstentions.jsonl``); most explain what the passages lack, a few
# go on to refute the claim or answer the question.
_INCONCLUSIVE_RE = re.compile(
    r"\b(?:cannot|can ?not|can't|unable to)\s+(?:be\s+)?(?:\w+\s+){0,2}?"
    r"(?:supported?|refuted?|confirm(?:ed)?|determined?)\b"
    r"|\bneither\s+(?:\w+\s+)?(?:supported|confirmed)\s+nor\s+refuted\b"
    r"|\bnot\s+(?:\w+\s+)?supported\s+or\s+refuted\b"
    r"|\bno\s+(?:\w+\s+)?(?:support|evidence)\s+(?:or|nor)\s+refut"
    r"|\b(?:insufficient|not enough)\s+(?:\w+\s+)?information\b"
    r"|\bno\s+information\s+to\s+support\b"
)
_VERDICT_RE = re.compile(
    r"\bcontrary to\b|\bcontradict"
    r"|\b(?:is|are)\s+not\s+supported\s+by\b"
    r"|\b(?:do|does)\s+not\s+support\s+the\s+claim\b"
)
_LACKING_RE = re.compile(
    r"\b(?:do|does|did)\s+not\s+(?:\w+\s+){0,2}?"
    r"(?:mention|provide|contain|discuss|address|specify|compare|define|give|state|make|"
    r"include|cover|extend|say|indicate|confirm|comment|offer|explain|establish|"
    r"specifically|directly|explicitly)\b"
    r"|\bnone\s+(?:of|\w+ly|(?:mention|provide|contain|discuss|address|specify|give|state|"
    r"include|say|indicate|report)s?)\b"
    r"|\bno\s+(?:\w+\s+)?(?:information|mention|data|statement|details?)\b"
    r"|\bnot\s+(?:\w+\s+)?(?:mentioned|specified|addressed|provided|stated|given|discussed)\b"
)


def _normalise(text: str) -> str:
    return " ".join(text.replace(chr(0x2019), "'").split())  # curly apostrophe


def classify_abstention(text: str) -> AbstentionKind:
    """Say whether ``text`` abstains with the prompt's fixed "I don't know" sentence.

    - ``"answer"``: the text does not start with the fixed sentence;
    - ``"bare"``: the fixed sentence and nothing else;
    - ``"explained"``: the fixed sentence followed by what the passages lack;
    - ``"answered"``: the fixed sentence followed by an answer anyway: a refutation
      of the question's claim, or a reply that never says information is missing.

    The rules are conservative: a continuation that both answers and says what is
    missing counts as explained, so the answer rate is not overstated.
    """
    norm = _normalise(text)
    head = ABSTAIN_TEXT.rstrip(".")
    if not norm.lower().startswith(head.lower()):
        return "answer"
    tail = remove_citations(norm[len(head) :].lstrip(". ")).strip()
    tail = " ".join(tail.split())
    if not tail:
        return "bare"
    lower = tail.lower()
    if _INCONCLUSIVE_RE.search(lower):
        return "explained"
    if _VERDICT_RE.search(lower):
        return "answered"
    return "explained" if _LACKING_RE.search(lower) else "answered"


def is_abstention(text: str) -> bool:
    """True when the answer abstains: the fixed "I don't know" reply, alone or explained.

    An answer that starts with the fixed sentence and then answers anyway is not an
    abstention; see :func:`classify_abstention`.
    """
    return classify_abstention(text) in ("bare", "explained")
