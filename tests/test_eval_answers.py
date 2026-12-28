import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rag_lab.eval.answers import (
    DEFAULT_JUDGE_PROMPT_VERSION,
    Judgement,
    LLMJudge,
    exact_match,
    load_judge_prompt,
    normalize_answer,
    parse_faithfulness,
    parse_json_object,
    parse_relevance,
    render,
    summarize,
    token_f1,
)
from rag_lab.generate.base import Answer
from rag_lab.models import Chunk

LABELS_FIXTURE = Path(__file__).parent / "fixtures" / "faithfulness_labels.jsonl"

# --- lexical metrics --------------------------------------------------------


def test_normalize_answer() -> None:
    assert normalize_answer("The  Eiffel Tower, in Paris! [1][2]") == "eiffel tower in paris"
    assert normalize_answer(f"An apple {chr(0x3010)}3{chr(0x3011)}.") == "apple"


def test_exact_match() -> None:
    assert exact_match("Paris [1].", ["paris", "Lyon"]) == 1.0
    assert exact_match("Paris, France", ["Paris"]) == 0.0
    with pytest.raises(ValueError):
        exact_match("x", [])


def test_token_f1_hand_computed() -> None:
    # pred tokens: paris france capital (3); gold: capital is paris (3); overlap 2
    # precision 2/3, recall 2/3 -> F1 2/3
    assert token_f1("Paris, France, capital", ["the capital is Paris"]) == pytest.approx(2 / 3)
    assert token_f1("Paris", ["Lyon", "paris"]) == 1.0
    assert token_f1("nothing shared", ["Paris"]) == 0.0
    assert token_f1("the", ["a"]) == 1.0  # both normalise to empty
    assert token_f1("", ["Paris"]) == 0.0
    # repeated tokens count only as often as they appear in both
    assert token_f1("yes yes yes", ["yes"]) == pytest.approx(0.5)


# --- prompts and parsing -----------------------------------------------------


def test_judge_prompts_are_versioned_templates() -> None:
    faith = load_judge_prompt("faithfulness", "v1")
    assert "$context" in faith
    assert "$answer" in faith
    assert "$question" in load_judge_prompt("relevance", "v1")
    with pytest.raises(ValueError):
        load_judge_prompt("relevance", "v9")
    with pytest.raises(ValueError):
        load_judge_prompt("toxicity", "v1")


def test_render_does_not_interpret_values() -> None:
    assert render("Q: $question", question="costs $5 {x} $answer") == "Q: costs $5 {x} $answer"


def test_parse_json_object() -> None:
    assert parse_json_object('```json\n{"score": 4, "reason": "ok"}\n```') == {
        "score": 4,
        "reason": "ok",
    }
    assert parse_json_object('<think>{"no": 1}</think>Sure: {"a": {"b": 2}} done') == {
        "a": {"b": 2}
    }
    with pytest.raises(ValueError):
        parse_json_object("no json here")
    with pytest.raises(ValueError):
        parse_json_object('{"unterminated": ')


def test_parse_faithfulness() -> None:
    claims = [{"claim": "a", "supported": True}, {"claim": "b", "supported": False}]
    score, parsed = parse_faithfulness({"claims": [*claims, {"claim": "c", "supported": True}]})
    assert score == pytest.approx(2 / 3)
    assert [c.claim for c in parsed] == ["a", "b", "c"]
    assert parse_faithfulness({"claims": []}) == (None, [])
    with pytest.raises(ValueError):
        parse_faithfulness({"verdict": "yes"})
    with pytest.raises(ValueError):
        parse_faithfulness({"claims": [{"claim": "a"}]})


def test_judge_defaults_to_prompt_v2_and_keeps_v1_selectable() -> None:
    assert DEFAULT_JUDGE_PROMPT_VERSION == "v2"
    assert _judge(_FakeCompletions([])).prompt_version == "v2"
    assert _judge(_FakeCompletions([]), prompt_version="v1").prompt_version == "v1"
    assert load_judge_prompt("faithfulness") == load_judge_prompt("faithfulness", "v2")


def test_faithfulness_v2_prompt_shows_the_question() -> None:
    faith = load_judge_prompt("faithfulness", "v2")
    for placeholder in ("$context", "$question", "$answer"):
        assert placeholder in faith
    assert "$question" not in load_judge_prompt("faithfulness", "v1")
    assert load_judge_prompt("relevance", "v2") == load_judge_prompt("relevance", "v1")


def test_parse_faithfulness_stance_format() -> None:
    # an answer that rejects a claim the passages contradict is faithful; one that
    # rejects a claim the passages say nothing about, or asserts a contradicted one, is not
    reply = {
        "claims": [
            {"claim": "X helps", "asserted": False, "passages": "contradict"},
            {"claim": "X harms", "asserted": True, "passages": "support"},
            {"claim": "Y helps", "asserted": False, "passages": "silent"},
            {"claim": "Z helps", "asserted": True, "passages": "contradict"},
        ]
    }
    score, parsed = parse_faithfulness(reply)
    assert score == pytest.approx(0.5)
    assert [c.supported for c in parsed] == [True, True, False, False]
    assert parsed[0].asserted is False
    assert parsed[0].passages == "contradict"
    # a stance-format claim ignores a stray 'supported' field
    stray = {"claim": "a", "asserted": True, "passages": "silent", "supported": True}
    assert parse_faithfulness({"claims": [stray]})[0] == 0.0


@pytest.mark.parametrize(
    "claim",
    [
        {"claim": "a", "asserted": "yes", "passages": "support"},
        {"claim": "a", "passages": "support"},
        {"claim": "a", "asserted": True, "passages": "maybe"},
    ],
)
def test_parse_faithfulness_stance_format_rejects(claim: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        parse_faithfulness({"claims": [claim]})


def test_hand_labelled_faithfulness_fixture() -> None:
    rows = [json.loads(line) for line in LABELS_FIXTURE.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 100
    assert {r["split"] for r in rows} == {"dev", "test"}
    assert sum(r["refutation"] for r in rows) == 50
    assert all(isinstance(r["faithful"], bool) and r["note"] for r in rows)
    assert len({(r["query_id"], r["answer"]) for r in rows}) == 100
    # dev and test never share an answer from the same generator for the same claim
    dev = {(r["query_id"], r["pipeline"].split(" -> ")[1]) for r in rows if r["split"] == "dev"}
    test = {(r["query_id"], r["pipeline"].split(" -> ")[1]) for r in rows if r["split"] == "test"}
    assert not dev & test


@pytest.mark.parametrize(("score", "expected"), [(1, 0.0), (3, 0.5), (5, 1.0), (4.0, 0.75)])
def test_parse_relevance(score: float, expected: float) -> None:
    assert parse_relevance({"score": score, "reason": "r"}) == (expected, "r")


@pytest.mark.parametrize("score", [0, 6, "5", True, None])
def test_parse_relevance_rejects(score: Any) -> None:
    with pytest.raises(ValueError):
        parse_relevance({"score": score})


# --- the judge with a fake client ---------------------------------------------


class _FakeCompletions:
    def __init__(self, replies: list[str]) -> None:
        self.replies = replies
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        message = SimpleNamespace(content=self.replies.pop(0))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=10),
        )


_CONTEXTS = [
    Chunk(id="x", doc_id="d1", text="The Eiffel Tower is in Paris.", position=0),
    Chunk(id="y", doc_id="d2", text="Bananas are yellow.", position=0),
]


def _answer(text: str = "It is in Paris [1].") -> Answer:
    return Answer(
        question="Where is the Eiffel Tower?",
        text=text,
        context_ids=["x", "y"],
        provider="groq",
        model="m",
        prompt_version="v1",
        latency_s=0.1,
    )


def _judge(fake: _FakeCompletions, **kwargs: Any) -> LLMJudge:
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return LLMJudge(model="j", client=client, retry_on=(), **kwargs)


def test_judge_scores_both_metrics() -> None:
    fake = _FakeCompletions(
        [
            json.dumps({"claims": [{"claim": "The tower is in Paris", "supported": True}]}),
            json.dumps({"score": 5, "reason": "direct"}),
        ]
    )
    result = _judge(fake, extra_body={"reasoning_effort": "low"}).judge(_answer(), _CONTEXTS)
    assert result.faithfulness == 1.0
    assert result.relevance == 1.0
    assert result.relevance_reason == "direct"
    assert result.errors == []
    assert (result.prompt_tokens, result.completion_tokens) == (200, 20)
    assert result.judge == "groq/j"

    faith_req, rel_req = fake.requests
    assert "[1] The Eiffel Tower is in Paris." in faith_req["messages"][1]["content"]
    assert "It is in Paris [1]." in faith_req["messages"][1]["content"]
    assert "Where is the Eiffel Tower?" in rel_req["messages"][1]["content"]
    assert "$" not in rel_req["messages"][1]["content"].split("Question:")[1].split("Reply")[0]
    assert faith_req["response_format"] == {"type": "json_object"}
    assert faith_req["temperature"] == 0.0
    assert faith_req["extra_body"] == {"reasoning_effort": "low"}


def test_judge_v2_shows_question_and_scores_rejections() -> None:
    claims = [
        {"claim": "The tower is in Lyon", "asserted": False, "passages": "contradict"},
        {"claim": "The tower is in Paris", "asserted": True, "passages": "support"},
    ]
    fake = _FakeCompletions([json.dumps({"claims": claims}), json.dumps({"score": 5})])
    answer = _answer("Not Lyon: it is in Paris [1].")
    result = _judge(fake, prompt_version="v2").judge(answer, _CONTEXTS)
    assert result.faithfulness == 1.0
    assert result.prompt_version == "v2"
    faith_prompt = fake.requests[0]["messages"][1]["content"]
    assert "Where is the Eiffel Tower?" in faith_prompt
    assert "$" not in faith_prompt


def test_judge_records_malformed_replies_without_raising() -> None:
    fake = _FakeCompletions(["I think it is fine.", json.dumps({"score": 9})])
    result = _judge(fake, json_mode=False).judge(_answer(), _CONTEXTS)
    assert result.faithfulness is None
    assert result.relevance is None
    assert len(result.errors) == 2
    assert result.errors[0].startswith("faithfulness:")
    assert "response_format" not in fake.requests[0]


def test_judge_skips_empty_answers_and_checks_contexts() -> None:
    fake = _FakeCompletions([])
    result = _judge(fake).judge(_answer(text="  "), _CONTEXTS)
    assert result.errors == ["empty answer"]
    assert fake.requests == []
    with pytest.raises(ValueError, match="context_ids"):
        _judge(fake).judge(_answer(), list(reversed(_CONTEXTS)))


def test_judge_abstention_has_no_faithfulness_score() -> None:
    fake = _FakeCompletions([json.dumps({"claims": []}), json.dumps({"score": 1})])
    result = _judge(fake).judge(_answer("I don't know based on the provided context."), _CONTEXTS)
    assert result.faithfulness is None
    assert result.relevance == 0.0
    assert result.errors == []


def test_summarize() -> None:
    def j(faith: float | None, rel: float | None, errors: int = 0) -> Judgement:
        return Judgement(
            question="q",
            faithfulness=faith,
            relevance=rel,
            errors=["e"] * errors,
            judge="g/j",
            prompt_version="v1",
            prompt_tokens=10,
            completion_tokens=1,
        )

    summary = summarize([j(1.0, 0.5), j(0.5, None, errors=1), j(None, 1.0)])
    assert summary == {
        "answers": 3,
        "faithfulness": 0.75,
        "faithfulness_n": 2,
        "relevance": 0.75,
        "relevance_n": 2,
        "judge_errors": 1,
        "judge_prompt_tokens": 30,
        "judge_completion_tokens": 3,
    }
    assert summarize([])["faithfulness"] is None


# --- real judge --------------------------------------------------------------


@pytest.mark.integration
def test_groq_judge_separates_faithful_from_unfaithful() -> None:
    from rag_lab.generate import configured_providers

    if "groq" not in configured_providers():
        pytest.skip("GROQ_API_KEY not configured")
    judge = LLMJudge(extra_body={"reasoning_effort": "low"})
    good = judge.judge(_answer("The Eiffel Tower is in Paris [1]."), _CONTEXTS)
    bad = judge.judge(_answer("The Eiffel Tower is in Rome and was built in 1650 [1]."), _CONTEXTS)
    assert good.errors == [] and bad.errors == []
    assert good.faithfulness == 1.0
    assert bad.faithfulness is not None and bad.faithfulness < 0.5
    assert good.relevance is not None and good.relevance >= 0.75
