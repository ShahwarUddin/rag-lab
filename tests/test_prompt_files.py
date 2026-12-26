"""Released prompt files must never change in place.

The experiment runner caches answers and judgements by prompt *version*, not by
prompt text, so editing ``answer_v2.txt`` would silently reuse answers written
with the old wording. Every released prompt is pinned here by its SHA-256; a
change in wording needs a new version file (and a new line in the manifest).
"""

import hashlib
import json
from pathlib import Path

import pytest

import rag_lab

PACKAGE = Path(rag_lab.__file__).parent
MANIFEST = Path(__file__).parent / "fixtures" / "prompt_sha256.json"
PINNED: dict[str, str] = json.loads(MANIFEST.read_text(encoding="utf-8"))


@pytest.mark.parametrize("relpath", sorted(PINNED))
def test_released_prompt_is_unchanged(relpath: str) -> None:
    path = PACKAGE / relpath
    assert path.is_file(), f"released prompt {relpath} was removed"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == PINNED[relpath], (
        f"{relpath} changed after release; add a new version file instead "
        "(cached answers and judgements are keyed by the version, not the text)"
    )


def test_manifest_covers_the_default_prompts() -> None:
    assert {
        "generate/prompts/answer_v1.txt",
        "eval/prompts/faithfulness_v1.txt",
        "eval/prompts/relevance_v1.txt",
    } <= set(PINNED)
