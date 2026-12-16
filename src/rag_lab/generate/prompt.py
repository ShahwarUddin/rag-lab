"""The answer prompt, context formatting and citation parsing shared by all generators.

Prompts are plain text files under ``prompts/`` named ``<name>_<version>.txt``; a
change to the wording gets a new version so old runs stay comparable.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import cache
from importlib import resources

from rag_lab.models import Chunk

DEFAULT_PROMPT_VERSION = "v1"
ABSTAIN_TEXT = "I don't know based on the provided context."

# [3] or [1, 4] or [1,4]; ranges and other bracketed text are ignored. gpt-oss models
# often cite with lenticular brackets (U+3010/U+3011) instead, and some models use
# fullwidth square brackets (U+FF3B/U+FF3D); both are accepted.
_OPEN = re.escape("[" + chr(0x3010) + chr(0xFF3B))
_CLOSE = re.escape("]" + chr(0x3011) + chr(0xFF3D))
_CITATION_RE = re.compile(rf"[{_OPEN}](\d+(?:\s*,\s*\d+)*)[{_CLOSE}]")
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
    for match in _CITATION_RE.finditer(text):
        for part in match.group(1).split(","):
            number = int(part)
            target = valid if 1 <= number <= n_contexts else invalid
            if number not in target:
                target.append(number)
    return valid, invalid


def remove_citations(text: str) -> str:
    """Replace every citation marker that :func:`parse_citations` reads with a space."""
    return _CITATION_RE.sub(" ", text)


def is_abstention(text: str) -> bool:
    """True when the answer is the prompt's fixed "I don't know" reply."""
    norm = " ".join(text.lower().replace(chr(0x2019), "'").split())  # curly apostrophe
    return norm.startswith(ABSTAIN_TEXT.lower().rstrip("."))
