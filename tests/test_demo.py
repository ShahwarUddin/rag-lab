import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from rag_lab.agent import AgentConfig, AgentTrace, ChatReply, TraceStep
from rag_lab.demo import DemoSession, list_configs, trace_rows
from rag_lab.experiment import ExperimentConfig, GeneratorConfig
from rag_lab.generate import Answer
from rag_lab.generate.prompt import is_abstention, parse_citations
from rag_lab.models import Chunk


class Gen:
    """Answers with a fixed text and records how often it was built and called."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.questions: list[str] = []

    @property
    def name(self) -> str:
        return "fake/gen"

    def generate(self, question: str, contexts: Sequence[Chunk]) -> Answer:
        self.questions.append(question)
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
            latency_s=0.1,
        )


class Chat:
    def __init__(self, *replies: dict[str, Any]) -> None:
        self.replies = [json.dumps(r) for r in replies]

    @property
    def name(self) -> str:
        return "fake/chat"

    def complete(self, messages: list[dict[str, str]]) -> ChatReply:
        return ChatReply(text=self.replies.pop(0), prompt_tokens=3, completion_tokens=1)


def _config(**overrides: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "demo",
        "dataset": {"name": "synthetic"},
        "question_template": "Q: {query}",
        "retrievers": [
            {"type": "bm25", "name": "bm25"},
            {"type": "dense", "name": "hashing", "embedder": "hashing", "params": {"dim": 64}},
            {"type": "hybrid", "name": "hybrid", "components": ["bm25", "hashing"]},
        ],
        "generators": [{"name": "g", "model": "m"}],
        "top_k": 2,
        "cache_dir": None,
    }
    data.update(overrides)
    return ExperimentConfig.model_validate(data)


def _session(gen: Gen, chat: Chat | None = None) -> tuple[DemoSession, list[str]]:
    built: list[str] = []

    def gen_factory(spec: GeneratorConfig) -> Gen:
        built.append(spec.name)
        return gen

    def chat_factory(spec: GeneratorConfig) -> Chat:
        if chat is None:
            raise AssertionError("no chat model expected")
        return chat

    return DemoSession(_config(), generator_factory=gen_factory, chat_factory=chat_factory), built


def test_plain_mode_without_verification_makes_no_chat_call() -> None:
    gen = Gen("Index funds track an index [1].")
    session, built = _session(gen)
    assert session.retriever_names == ["bm25", "hashing", "hybrid"]
    assert session.generator_names == ["g"]

    result = session.ask("  Why do index funds have   low fees? ", "hybrid", "g", verify=False)
    assert result.mode == "plain"
    assert result.query == "Why do index funds have low fees?"
    assert result.question == "Q: Why do index funds have low fees?"
    assert gen.questions == [result.question]
    assert [p.number for p in result.passages] == [1, 2]
    top = result.passages[0]
    assert (top.chunk.doc_id, top.title, top.cited, top.relevance) == ("d1", "Index funds", True, 2)
    assert not result.passages[1].cited
    assert result.relevant_in_context == 1
    assert result.checks == []
    assert top.supported is None
    assert [s.kind for s in result.trace.steps] == ["retrieve", "answer"]

    session.ask("How do plants make glucose?", "bm25", "g", verify=False)
    assert built == ["g"]  # the generator is built once


def test_free_question_has_no_relevance() -> None:
    session, _ = _session(Gen("I don't know based on the provided context."))
    result = session.ask("What is a bond?", "hashing", "g", verify=False)
    assert all(p.relevance is None for p in result.passages)
    assert result.relevant_in_context is None
    assert result.answer.abstained


def test_hybrid_builds_its_components_on_demand() -> None:
    session, _ = _session(Gen("x"))
    session.ask("Which organelle produces ATP?", "hybrid", "g", verify=False)
    assert set(session._retrievers) == {"bm25", "hashing", "hybrid"}


def test_plain_mode_verifies_citations() -> None:
    chat = Chat(
        {
            "checks": [
                {"statement": 1, "passage": 1, "supported": True},
                {"statement": 1, "passage": 2, "supported": False},
            ]
        }
    )
    session, _ = _session(Gen("Index funds track an index [1][2]."), chat)
    result = session.ask("Why do index funds have low fees?", "hybrid", "g")
    assert [(c.passage, c.supported) for c in result.checks] == [(1, True), (2, False)]
    assert [p.supported for p in result.passages] == [True, False]
    # the rejected citation is dropped from the answer by default; the draft keeps it
    assert result.answer.text == "Index funds track an index [1]."
    assert [p.cited for p in result.passages] == [True, False]
    assert result.draft is not None and result.draft.text.endswith("[1][2].")
    rows = trace_rows(result.trace)
    assert [r["step"] for r in rows[-2:]] == ["verify", "repair"]
    assert rows[-2]["summary"] == "1 of 2 citations supported"
    assert rows[-1]["summary"] == "drop: 1 rejected citations removed"


def test_plain_mode_can_only_report_rejected_citations() -> None:
    chat = Chat({"checks": [{"statement": 1, "passage": 2, "supported": False}]})
    session, _ = _session(Gen("Index funds track an index [2]."), chat)
    result = session.ask("Why are fees low?", "hybrid", "g", on_unsupported="report")
    assert result.answer.text == "Index funds track an index [2]."
    assert result.draft is None
    assert [p.supported for p in result.passages] == [None, False]


def test_agent_mode_runs_the_loop() -> None:
    chat = Chat(
        {"queries": ["index fund costs"]},
        {"sufficient": True, "missing": "", "query": ""},
    )
    session, _ = _session(Gen("Low fees [1]."), chat)
    config = AgentConfig(max_queries=1, max_rounds=2, k=2, max_contexts=2, verify=False)
    result = session.ask("Why do index funds have low fees?", "bm25", "g", agent=config)
    assert result.mode == "agent"
    assert [s.kind for s in result.trace.steps] == [
        "decompose",
        "retrieve",
        "retrieve",
        "decide",
        "answer",
    ]
    assert result.trace.steps[1].data["query"] == "Why do index funds have low fees?"
    summaries = [r["summary"] for r in trace_rows(result.trace)]
    assert summaries[0] == "queries: index fund costs"
    assert summaries[3] == "evidence suffices"


def test_empty_question_is_rejected() -> None:
    session, _ = _session(Gen("x"))
    with pytest.raises(ValueError, match="empty"):
        session.ask("   ", "bm25", "g")


def test_trace_rows_report_errors_and_follow_ups() -> None:
    trace = AgentTrace(question="q")
    trace.add(TraceStep(kind="decompose", round=0, error="not JSON", prompt_tokens=5))
    trace.add(
        TraceStep(
            kind="decide",
            round=1,
            data={"sufficient": False, "missing": "dates", "query": "when"},
            latency_s=0.123,
            prompt_tokens=7,
            completion_tokens=2,
        )
    )
    assert trace_rows(trace) == [
        {"step": "decompose", "round": 0, "summary": "error: not JSON", "latency s": 0.0,
         "tokens": 5},
        {"step": "decide", "round": 1, "summary": "follow up: 'when' (missing: dates)",
         "latency s": 0.12, "tokens": 9},
    ]  # fmt: skip


def test_list_configs_keeps_experiment_configs_only(tmp_path: Path) -> None:
    (tmp_path / "a_retrieval.yaml").write_text("name: r\nks: [1]\n", encoding="utf-8")
    (tmp_path / "b_rag.yaml").write_text(
        _config().model_dump_json(exclude={"cache_dir", "output_dir"}), encoding="utf-8"
    )
    (tmp_path / "c_broken.yaml").write_text("name: [", encoding="utf-8")
    assert [p.name for p in list_configs(tmp_path)] == ["b_rag.yaml"]


def test_repository_rag_configs_are_listed() -> None:
    names = {p.name for p in list_configs(Path("configs"))}
    assert "rag_scifact_e2e.yaml" in names
    assert "retrieval_fiqa.yaml" not in names
