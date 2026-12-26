import json
from pathlib import Path

import pytest

from rag_lab.generate.prompt import ABSTAIN_TEXT, classify_abstention, is_abstention

FIXTURE = Path(__file__).parent / "fixtures" / "abstentions.jsonl"


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("Yes, the passages support it [1].", "answer"),
        ("Yes [1]. I don't know the rest.", "answer"),
        (ABSTAIN_TEXT, "bare"),
        ("I don" + chr(0x2019) + "t know based on the provided  context", "bare"),
        (ABSTAIN_TEXT + " [1][2]", "bare"),
        (ABSTAIN_TEXT + " The passages do not mention albendazole.", "explained"),
        (ABSTAIN_TEXT + " [1][2][3] do not contain information about Arginine 90.", "explained"),
        (ABSTAIN_TEXT + " None of the passages give a percentage.", "explained"),
        (
            ABSTAIN_TEXT + " The passages discuss risk factors of SIDS, but none provide "
            "specific percentages by age.",
            "explained",
        ),
        (ABSTAIN_TEXT + " Two passages concern mice; none mentions humans.", "explained"),
        (
            ABSTAIN_TEXT + " Passage [1] concerns chickens [1]. Therefore, the claim cannot be "
            "supported or refuted by the given passages.",
            "explained",
        ),
        (
            ABSTAIN_TEXT + " The passages do not support the claim that X helps. Instead, "
            "Passage [1] states that X correlated with poor prognosis.",
            "answered",
        ),
        (
            ABSTAIN_TEXT + " The passages suggest open-access articles are cited more, "
            "contrary to the claim [1].",
            "answered",
        ),
        (
            ABSTAIN_TEXT + " Hedging protects against currency moves but costs returns [3]. "
            "A lower hedge ratio suits equities [4].",
            "answered",
        ),
        (
            # Answers and says what is missing: the conservative rule keeps the abstention.
            ABSTAIN_TEXT + " Books by Hull are recommended [4]. The context does not provide "
            "other titles.",
            "explained",
        ),
    ],
)
def test_classify_abstention(text: str, kind: str) -> None:
    assert classify_abstention(text) == kind
    assert is_abstention(text) == (kind in ("bare", "explained"))


def test_labelled_continuations_have_no_false_answers() -> None:
    """230 hand-labelled answers that start with the fixed sentence and continue."""
    rows = [json.loads(line) for line in FIXTURE.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 230
    answered = [r for r in rows if r["label"] == "answered"]
    predicted = [r for r in rows if not is_abstention(r["text"])]
    false_answers = [r for r in predicted if r["label"] != "answered"]
    assert false_answers == []
    assert len(predicted) >= 9 and len(answered) == 12
