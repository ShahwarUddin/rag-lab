import pytest

from rag_lab.agent.citations import edit_citations


@pytest.mark.parametrize(
    ("sentence", "bad", "expected"),
    [
        # trailing markers: removed with their space, as before
        ("Rates rose [2].", {2}, "Rates rose."),
        ("Rates rose [1][2].", {1}, "Rates rose [2]."),
        ("Rates rose [1, 2].", {2}, "Rates rose [1]."),
        ("Rates rose [1], [2].", {1}, "Rates rose [2]."),
        ("Rates rose [1], [2], [3].", {2}, "Rates rose [1], [3]."),
        ("It is supported by the passages [1][3].", {1, 3}, "It is supported by the passages."),
        ("Rates rose [2].", {5}, "Rates rose [2]."),
        # lists that keep markers are re-joined
        (
            "As shown in passages [1] and [2], X.",
            {2},
            "As shown in passage [1], X.",
        ),
        (
            "Passages [1], [2], and [3] show X.",
            {2},
            "Passages [1] and [3] show X.",
        ),
        (
            "Passages [1], [2] and [3] show X.",
            {1},
            "Passages [2] and [3] show X.",
        ),
        (
            "Passages [1], [2], and [3] show X.",
            {4},
            "Passages [1], [2], and [3] show X.",
        ),
        ("Either [1] or [2] says X.", {1}, "Either [2] says X."),
        # a plural noun left with one marker becomes singular, and its verb agrees
        ("Passages [1] and [3] both indicate X.", {3}, "Passage [1] indicates X."),
        ("Passages [1][3] do not discuss X.", {1}, "Passage [3] does not discuss X."),
        ("[1] and [2] are about X.", {2}, "[1] is about X."),
        ("[1, 2] imply X.", {1}, "[2] implies X."),
        ("[1] and [2] discuss X.", {1}, "[2] discusses X."),
        # unknown verbs are left alone
        ("Passages [1] and [2] tackle X.", {2}, "Passage [1] tackle X."),
        # a determiner keeps the plural: "the passages [1]" reads fine
        ("The passages [1] and [2] show X.", {2}, "The passages [1] show X."),
        # a noun that loses every marker becomes "a passage" / "some passages"
        ("Passage [1] states that X.", {1}, "A passage states that X."),
        ("Specifically, Passage [1] states X.", {1}, "Specifically, a passage states X."),
        ("According to Passage [2], X.", {2}, "According to a passage, X."),
        ("X is presented in Passage [1].", {1}, "X is presented in a passage."),
        ("According to [1], X.", {1}, "According to a passage, X."),
        ("This is mentioned in [4], where X.", {4}, "This is mentioned in a passage, where X."),
        (
            "It is further supported by [2], which X.",
            {2},
            "It is further supported by a passage, which X.",
        ),
        ("[1] states that X.", {1}, "A passage states that X."),
        ("Passages [1] and [2] both show X.", {1, 2}, "Some passages show X."),
        ("[1] and [3] both indicate X.", {1, 3}, "Some passages indicate X."),
        ("In passages [1] and [2], X.", {1, 2}, "In some passages, X."),
        # both kinds in one sentence
        ("Passage [1] states X [1][2].", {1}, "A passage states X [2]."),
        # lenticular brackets keep their style
        ("Passages 【1】 and 【2】 show X.", {2}, "Passage 【1】 shows X."),
    ],
)
def test_edit_citations(sentence: str, bad: set[int], expected: str) -> None:
    assert edit_citations(sentence, bad) == expected


def test_edit_citations_without_markers_is_identity() -> None:
    assert edit_citations("No citations here.", {1}) == "No citations here."
    assert edit_citations("", {1}) == ""
