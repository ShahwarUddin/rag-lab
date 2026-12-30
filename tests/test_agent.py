import json
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rag_lab.agent import (
    Agent,
    AgentConfig,
    AgentTrace,
    ChatReply,
    EvidencePool,
    OpenAICompatibleChat,
    load_agent_prompt,
)
from rag_lab.agent.loop import (
    drop_citations,
    normalize_query,
    parse_checks,
    parse_decision,
    parse_queries,
    split_statements,
)
from rag_lab.generate.base import Answer
from rag_lab.generate.prompt import ABSTAIN_TEXT, is_abstention, parse_citations
from rag_lab.index.bm25 import BM25Index
from rag_lab.models import Chunk, RetrievedChunk

TEXTS = {
    "paris": "Paris is the capital of France and its largest city.",
    "seine": "The Seine river flows through Paris before reaching the English Channel.",
    "berlin": "Berlin is the capital of Germany.",
    "spree": "The Spree river flows through Berlin.",
    "rome": "Rome is the capital of Italy.",
    "tiber": "The Tiber river flows through Rome.",
}


def _index() -> BM25Index:
    return BM25Index([Chunk(id=k, doc_id=k, text=v, position=0) for k, v in TEXTS.items()])


class ScriptedChat:
    """Returns the scripted replies in order and records every prompt."""

    def __init__(self, *replies: dict[str, Any] | str) -> None:
        self.replies = [r if isinstance(r, str) else json.dumps(r) for r in replies]
        self.prompts: list[str] = []

    @property
    def name(self) -> str:
        return "fake/chat"

    def complete(self, messages: list[dict[str, str]]) -> ChatReply:
        self.prompts.append(messages[-1]["content"])
        return ChatReply(text=self.replies.pop(0), prompt_tokens=10, completion_tokens=2)


class FixedGenerator:
    """Answers every question with the same text and records the contexts it saw."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.contexts: list[Chunk] = []

    @property
    def name(self) -> str:
        return "fake/gen"

    def generate(self, question: str, contexts: Sequence[Chunk]) -> Answer:
        self.contexts = list(contexts)
        valid, invalid = parse_citations(self.text, len(contexts))
        return Answer(
            question=question,
            text=self.text,
            context_ids=[c.id for c in contexts],
            cited_ids=[contexts[i - 1].id for i in valid],
            invalid_citations=invalid,
            abstained=is_abstention(self.text),
            provider="fake",
            model="gen",
            prompt_version="v1",
            prompt_tokens=100,
            completion_tokens=20,
            latency_s=0.5,
        )


def _hit(cid: str, rank: int) -> RetrievedChunk:
    return RetrievedChunk(chunk=Chunk(id=cid, doc_id=cid, text=cid, position=0), score=0, rank=rank)


# --- prompts and parsing ----------------------------------------------------


def test_prompts_are_versioned() -> None:
    assert "$question" in load_agent_prompt("decompose")
    assert "$searched" in load_agent_prompt("decide")
    assert "$statements" in load_agent_prompt("verify")
    with pytest.raises(ValueError, match="unknown agent prompt version"):
        load_agent_prompt("decide", "v99")
    with pytest.raises(ValueError, match="unknown agent prompt"):
        load_agent_prompt("../answer")


def test_parse_queries_cleans_dedups_and_caps() -> None:
    text = '```json\n{"queries": ["a  b", "A b?", "", 3, "c", "d"]}\n```'
    assert parse_queries(text, 2) == ["a b", "c"]
    with pytest.raises(ValueError, match="queries"):
        parse_queries('{"query": "x"}', 2)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('{"sufficient": true, "missing": "", "query": ""}', (True, "", "")),
        (
            '{"sufficient": "False", "missing": "x", "query": " river  Rome "}',
            (False, "x", "river Rome"),
        ),
        ('{"sufficient": false, "missing": null, "query": null}', (False, "", "")),
    ],
)
def test_parse_decision(text: str, expected: tuple[bool, str, str]) -> None:
    assert parse_decision(text) == expected


@pytest.mark.parametrize("text", ['{"sufficient": "maybe"}', '{"query": "x"}', "no json"])
def test_parse_decision_rejects_malformed(text: str) -> None:
    with pytest.raises(ValueError):
        parse_decision(text)


def test_parse_checks_skips_malformed_entries() -> None:
    text = json.dumps(
        {
            "checks": [
                {"statement": 1, "passage": 2, "supported": True},
                {"statement": 2, "passage": 1, "supported": "yes"},
                "junk",
                {"statement": 2, "passage": 3, "supported": False},
            ]
        }
    )
    assert parse_checks(text) == {(1, 2): True, (2, 3): False}
    with pytest.raises(ValueError):
        parse_checks('{"verdicts": []}')


def test_split_statements_keeps_cited_sentences() -> None:
    text = "Paris is the capital [1]. It is big. The Seine flows there. [2][3] Out of range [9]."
    assert split_statements(text, 3) == [
        ("Paris is the capital [1].", [1]),
        ("The Seine flows there. [2][3]", [2, 3]),
    ]
    assert split_statements("", 3) == []


def test_split_statements_handles_other_whitespace() -> None:
    text = "  Paris [1].\n\n[2] Rome is in Italy [3]!  "
    assert split_statements(text, 3) == [
        ("Paris [1].\n\n[2]", [1, 2]),
        ("Rome is in Italy [3]!", [3]),
    ]


def test_split_statements_keeps_a_leading_subject_marker() -> None:
    text = "I don't know. [4] discusses X. [1][2] do not mention Y. Z holds. [3] Next."
    assert split_statements(text, 4) == [
        ("[4] discusses X.", [4]),
        ("[1][2] do not mention Y.", [1, 2]),
        ("Z holds. [3]", [3]),
    ]


def test_drop_citations_rewrites_noun_citations() -> None:
    text = "Rates rose [1]. Passages [1] and [2] show why. [2] says so too."
    assert drop_citations(text, 2, {2: {2}, 3: {2}}) == (
        "Rates rose [1]. Passage [1] shows why. A passage says so too."
    )


@pytest.mark.parametrize(
    ("rejected", "expected"),
    [
        ({}, "Paris is the capital [1, 2]. The Seine flows there. [2][3] Rome [2]."),
        ({1: {2}}, "Paris is the capital [1]. The Seine flows there. [2][3] Rome [2]."),
        ({1: {1, 2}}, "Paris is the capital. The Seine flows there. [2][3] Rome [2]."),
        ({2: {2, 3}}, "Paris is the capital [1, 2]. The Seine flows there. Rome [2]."),
        ({2: {3}, 3: {2}}, "Paris is the capital [1, 2]. The Seine flows there. [2] Rome."),
        ({2: {2}, 3: {2}}, "Paris is the capital [1, 2]. The Seine flows there. [3] Rome."),
        ({9: {1}}, "Paris is the capital [1, 2]. The Seine flows there. [2][3] Rome [2]."),
    ],
)
def test_drop_citations_edits_only_the_named_sentence(
    rejected: dict[int, set[int]], expected: str
) -> None:
    text = "Paris is the capital [1, 2]. The Seine flows there. [2][3] Rome [2]."
    assert drop_citations(text, 3, rejected) == expected


def test_normalize_query() -> None:
    assert normalize_query("  Capital of FRANCE? ") == "capital of france"


# --- evidence pool ----------------------------------------------------------


def test_evidence_pool_fuses_ranks_and_reports_new_ids() -> None:
    pool = EvidencePool(rrf_k=10)
    assert pool.add([_hit("a", 1), _hit("b", 2)]) == ["a", "b"]
    assert pool.add([_hit("b", 1), _hit("c", 2)]) == ["c"]
    assert len(pool) == 3
    # b: 1/12 + 1/11 beats a: 1/11; c ties a on score but was found later
    assert [c.id for c in pool.top(3)] == ["b", "a", "c"]
    assert [c.id for c in pool.top(1)] == ["b"]


def test_evidence_pool_weights_a_search() -> None:
    def order(weight: float) -> list[str]:
        pool = EvidencePool(rrf_k=1)
        pool.add([_hit("a", 1), _hit("b", 2)], weight=weight)
        pool.add([_hit("b", 1), _hit("c", 2)])
        return [c.id for c in pool.top(3)]

    assert order(1.0) == ["b", "a", "c"]  # b: 1/3 + 1/2 beats a: 1/2
    assert order(4.0) == ["a", "b", "c"]  # a: 4/2 beats b: 4/3 + 1/2
    pool = EvidencePool()
    with pytest.raises(ValueError, match="weight"):
        pool.add([_hit("d", 1)], weight=0.0)


# --- the loop ---------------------------------------------------------------


def test_plain_mode_matches_plain_retrieval() -> None:
    chat = ScriptedChat()
    gen = FixedGenerator("Paris [1].")
    config = AgentConfig(decompose=False, max_rounds=1, verify=False, k=3, max_contexts=3)
    result = Agent(_index(), gen, chat, config).run("capital of France")
    assert chat.prompts == []
    plain = [h.chunk.id for h in _index().search("capital of France", k=3)]
    assert result.answer.context_ids == plain
    assert result.trace.stop_reason == "max_rounds"
    assert [s.kind for s in result.trace.steps] == ["retrieve", "answer"]
    assert result.citation_checks == []
    assert result.supported_citation_rate is None


def test_full_loop_decomposes_follows_up_and_verifies(tmp_path: Path) -> None:
    chat = ScriptedChat(
        {"queries": ["capital of France", "Paris river", "Capital of France?"]},
        {"sufficient": False, "missing": "the river", "query": "capital of Italy"},
        {"sufficient": True, "missing": "", "query": ""},
        {
            "checks": [
                {"statement": 1, "passage": 1, "supported": True},
                {"statement": 2, "passage": 2, "supported": False},
            ]
        },
    )
    gen = FixedGenerator("Paris is the capital [1]. The Seine flows through it [2][3].")
    config = AgentConfig(k=2, max_contexts=3, max_queries=3)
    result = Agent(_index(), gen, chat, config).run("Which river flows through the French capital?")

    trace = result.trace
    kinds = [s.kind for s in trace.steps]
    assert kinds == [
        "decompose",
        "retrieve",
        "retrieve",
        "retrieve",
        "decide",
        "retrieve",
        "decide",
        "answer",
        "verify",
    ]
    assert trace.stop_reason == "sufficient"
    # the question is searched first; duplicate sub-queries are dropped
    queries = [s.data["query"] for s in trace.steps if s.kind == "retrieve"]
    assert queries == [
        "Which river flows through the French capital?",
        "capital of France",
        "Paris river",
        "capital of Italy",
    ]
    assert [s.round for s in trace.steps if s.kind == "retrieve"] == [1, 1, 1, 2]
    assert trace.searches == 4
    assert trace.llm_calls == 5
    assert trace.prompt_tokens == 4 * 10 + 100
    assert trace.completion_tokens == 4 * 2 + 20
    assert "capital of Italy" not in chat.prompts[1]  # first decide sees round-1 searches
    assert "- Paris river" in chat.prompts[1]
    # paris and berlin were found twice; spree is the first single hit
    assert result.answer.context_ids == ["paris", "berlin", "spree"]
    assert len(gen.contexts) == 3

    checks = [(c.statement[:5], c.passage, c.supported) for c in result.citation_checks]
    assert checks == [("Paris", 1, True), ("The S", 2, False), ("The S", 3, None)]
    assert result.citation_checks[0].chunk_id == result.answer.context_ids[0]
    assert result.supported_citation_rate == 0.5
    verify_prompt = chat.prompts[-1]
    assert "S2 (cites 2, 3): The Seine flows through it" in verify_prompt
    assert "[1] " in verify_prompt and "[3] " in verify_prompt

    out = tmp_path / "traces.jsonl"
    trace.write_jsonl(out)
    trace.write_jsonl(out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert AgentTrace.model_validate_json(lines[0]) == trace


def test_loop_stops_on_repeated_query() -> None:
    chat = ScriptedChat({"sufficient": False, "missing": "x", "query": "Capital of Italy!"})
    config = AgentConfig(decompose=False, verify=False)
    result = Agent(_index(), FixedGenerator("Rome [1]."), chat, config).run("capital of Italy")
    assert result.trace.stop_reason == "repeated_query"
    assert result.trace.searches == 1


def test_loop_stops_when_a_search_finds_nothing_new() -> None:
    chat = ScriptedChat({"sufficient": False, "missing": "x", "query": "capital Italy"})
    config = AgentConfig(decompose=False, verify=False, k=2, max_contexts=2)
    result = Agent(_index(), FixedGenerator("Rome [1]."), chat, config).run("capital of Italy")
    assert result.trace.stop_reason == "no_new_evidence"
    assert result.trace.searches == 2
    assert result.trace.llm_calls == 2  # one decide plus the answer


def test_loop_stops_after_max_rounds() -> None:
    chat = ScriptedChat({"sufficient": False, "missing": "x", "query": "Tiber river"})
    config = AgentConfig(decompose=False, verify=False, max_rounds=2, k=1)
    result = Agent(_index(), FixedGenerator("Rome [1]."), chat, config).run("capital of Italy")
    assert result.trace.stop_reason == "max_rounds"
    assert result.trace.searches == 2
    assert len(chat.prompts) == 1


def test_malformed_replies_are_recorded_not_raised() -> None:
    chat = ScriptedChat("not json", "still not json", "nope")
    gen = FixedGenerator("Rome is the capital [1].")
    result = Agent(_index(), gen, chat, AgentConfig()).run("capital of Italy")
    errors = [(s.kind, s.error is not None) for s in result.trace.steps if s.kind != "retrieve"]
    assert errors == [("decompose", True), ("decide", True), ("answer", False), ("verify", True)]
    assert result.trace.stop_reason == "no_query"
    assert [c.supported for c in result.citation_checks] == [None]


def test_abstention_is_not_verified() -> None:
    chat = ScriptedChat({"sufficient": True})
    config = AgentConfig(decompose=False)
    result = Agent(_index(), FixedGenerator(ABSTAIN_TEXT), chat, config).run("capital of Spain")
    assert result.citation_checks == []
    assert [s.kind for s in result.trace.steps][-1] == "answer"


def test_first_search_can_differ_from_the_question() -> None:
    chat = ScriptedChat({"queries": ["capital of Italy", "Tiber river"]}, {"sufficient": True})
    config = AgentConfig(verify=False)
    agent = Agent(_index(), FixedGenerator("Rome [1]."), chat, config)
    result = agent.run("Is this claim supported? Claim: capital of Italy", query="capital of Italy")
    queries = [s.data["query"] for s in result.trace.steps if s.kind == "retrieve"]
    assert queries == ["capital of Italy", "Tiber river"]  # the repeat of the query is dropped
    assert "Claim: capital of Italy" in chat.prompts[0]
    assert result.answer.question.startswith("Is this claim")


def test_first_search_weight_keeps_the_first_search_on_top() -> None:
    plain = [h.chunk.id for h in _index().search("capital of Italy", k=3)]

    def contexts(weight: float) -> list[str]:
        chat = ScriptedChat({"queries": ["Tiber river Seine river"]}, {"sufficient": True})
        config = AgentConfig(verify=False, k=3, max_contexts=3, first_search_weight=weight)
        result = Agent(_index(), FixedGenerator("Rome [1]."), chat, config).run("capital of Italy")
        weights = [s.data["weight"] for s in result.trace.steps if s.kind == "retrieve"]
        assert weights == [weight, 1.0]
        return result.answer.context_ids

    assert contexts(1.0) != plain
    assert contexts(10.0) == plain


# --- chat model -------------------------------------------------------------


class FakeClient:
    def __init__(self, content: str) -> None:
        self.requests: list[dict[str, Any]] = []
        self.content = content
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **request: Any) -> Any:
        self.requests.append(request)
        message = SimpleNamespace(content=self.content)
        usage = SimpleNamespace(prompt_tokens=7, completion_tokens=3)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


def test_openai_compatible_chat() -> None:
    client = FakeClient('<think>hmm</think>{"queries": []}')
    chat = OpenAICompatibleChat("qwen", provider="vllm", client=client, retry_on=())
    reply = chat.complete([{"role": "user", "content": "hi"}])
    assert reply.text == '{"queries": []}'
    assert (reply.prompt_tokens, reply.completion_tokens) == (7, 3)
    assert chat.name == "vllm/qwen"
    request = client.requests[0]
    assert request["response_format"] == {"type": "json_object"}
    assert request["seed"] == 0
    with pytest.raises(KeyError):
        OpenAICompatibleChat("m", provider="nope", client=client)
    with pytest.raises(ValueError):
        OpenAICompatibleChat("m", max_tokens=0, client=client)


# --- repair -------------------------------------------------------------------


class ScriptedGenerator(FixedGenerator):
    """Answers with the scripted texts in order."""

    def __init__(self, *texts: str) -> None:
        super().__init__(texts[0])
        self.texts = list(texts)
        self.seen: list[list[str]] = []

    def generate(self, question: str, contexts: Sequence[Chunk]) -> Answer:
        self.text = self.texts.pop(0)
        self.seen.append([c.id for c in contexts])
        return super().generate(question, contexts)


def _checks(*verdicts: tuple[int, int, bool]) -> dict[str, Any]:
    return {"checks": [{"statement": s, "passage": p, "supported": ok} for s, p, ok in verdicts]}


PLAIN = {"decompose": False, "max_rounds": 1, "k": 3, "max_contexts": 3}


def test_report_mode_leaves_the_answer_alone() -> None:
    chat = ScriptedChat(_checks((1, 1, False)))
    result = Agent(_index(), FixedGenerator("Paris [1]."), chat, AgentConfig(**PLAIN)).run(
        "capital of France"
    )
    assert result.answer.text == "Paris [1]."
    assert result.draft is None and result.dropped == []
    assert [s.kind for s in result.trace.steps] == ["retrieve", "answer", "verify"]


def test_drop_mode_removes_rejected_citations() -> None:
    chat = ScriptedChat(_checks((1, 1, True), (1, 2, False), (2, 2, True)))
    gen = FixedGenerator("Paris is the capital [1][2]. The Seine flows there [2].")
    config = AgentConfig(**PLAIN, on_unsupported="drop")
    result = Agent(_index(), gen, chat, config).run("capital of France")
    assert result.answer.text == "Paris is the capital [1]. The Seine flows there [2]."
    assert result.draft is not None and result.draft.text == gen.text
    assert [(c.statement[:5], c.passage) for c in result.dropped] == [("Paris", 2)]
    assert result.answer.cited_ids == result.answer.context_ids[:2]
    steps = result.trace.steps
    assert [s.kind for s in steps] == ["retrieve", "answer", "verify", "repair"]
    assert steps[-1].data["removed_ids"] == [] and steps[-1].data["text"] == result.answer.text
    assert result.trace.llm_calls == 2


def test_drop_mode_does_nothing_when_every_citation_holds() -> None:
    chat = ScriptedChat(_checks((1, 1, True)))
    config = AgentConfig(**PLAIN, on_unsupported="drop")
    result = Agent(_index(), FixedGenerator("Paris [1]."), chat, config).run("capital of France")
    assert result.draft is None
    assert result.trace.steps[-1].kind == "verify"


def test_reanswer_mode_answers_again_without_rejected_passages() -> None:
    chat = ScriptedChat(
        _checks((1, 1, True), (2, 2, False), (2, 3, False)),
        _checks((1, 1, True), (2, 2, False)),
    )
    gen = ScriptedGenerator("Paris [1]. The Seine [2][3].", "Paris [1]. The Seine [1][2].")
    config = AgentConfig(**{**PLAIN, "k": 5}, on_unsupported="reanswer")
    result = Agent(_index(), gen, chat, config).run("capital of France river Seine")
    first, second = gen.seen
    pool = [h.chunk.id for h in _index().search("capital of France river Seine", k=5)]
    assert first == pool[:3]
    # passages 2 and 3 supported nothing: they leave, the next two from the pool come in
    assert second == [pool[0], *pool[3:5]]
    assert result.draft is not None and result.draft.text == "Paris [1]. The Seine [2][3]."
    assert result.answer.text == "Paris [1]. The Seine [1]."
    # the checks are those of the new answer; a missing verdict is not a rejection
    verdicts = [(c.passage, c.supported) for c in result.citation_checks]
    assert verdicts == [(1, True), (1, None), (2, False)]
    kinds = [s.kind for s in result.trace.steps]
    assert kinds == ["retrieve", "answer", "verify", "answer", "verify", "repair"]
    assert result.trace.steps[3].data["repair"] is True
    assert result.trace.steps[-1].data["removed_ids"] == pool[1:3]
    assert result.trace.llm_calls == 4


def test_reanswer_mode_keeps_a_passage_that_supports_something() -> None:
    chat = ScriptedChat(_checks((1, 1, True), (2, 1, False)))
    gen = ScriptedGenerator("Paris [1]. The Seine [1].")
    config = AgentConfig(**PLAIN, on_unsupported="reanswer")
    result = Agent(_index(), gen, chat, config).run("capital of France")
    assert len(gen.seen) == 1  # nothing to remove, so only the citation is dropped
    assert result.answer.text == "Paris [1]. The Seine."


def test_reanswer_may_abstain() -> None:
    chat = ScriptedChat(_checks((1, 1, False)))
    gen = ScriptedGenerator("Paris [1].", ABSTAIN_TEXT)
    config = AgentConfig(**PLAIN, on_unsupported="reanswer")
    result = Agent(_index(), gen, chat, config).run("capital of France")
    assert result.answer.abstained
    assert result.citation_checks == [] and result.dropped == []
    assert [s.kind for s in result.trace.steps][-2:] == ["answer", "repair"]
