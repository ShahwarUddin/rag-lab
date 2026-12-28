import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from rag_lab.agent import ChatReply
from rag_lab.env import MissingAPIKeyError
from rag_lab.eval.answers import Judgement
from rag_lab.experiment import ExperimentConfig, GeneratorConfig, JudgeConfig, run_experiment
from rag_lab.experiment.cache import JsonCache, cache_key
from rag_lab.experiment.runner import (
    _judge_params,
    run_directory,
    summarize_answers,
    summarize_judgements,
    write_report,
)
from rag_lab.generate import Answer
from rag_lab.models import Chunk

ABSTAIN = "I don't know based on the provided context."


def _config(tmp_path: Path, **overrides: Any) -> ExperimentConfig:
    data: dict[str, Any] = {
        "name": "exp",
        "dataset": {"name": "synthetic"},
        "retrievers": [
            {"type": "bm25", "name": "bm25"},
            {"type": "dense", "name": "hashing", "embedder": "hashing", "params": {"dim": 64}},
        ],
        "generators": [{"name": "fake", "model": "m"}],
        "top_k": 2,
        "cache_dir": str(tmp_path / "cache"),
        "output_dir": str(tmp_path / "runs"),
    }
    data.update(overrides)
    return ExperimentConfig.model_validate(data)


class FakeGenerator:
    """Cites passage 1, except that it abstains on questions about plants."""

    def __init__(self, label: str = "fake") -> None:
        self.label = label
        self.calls = 0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return self.label

    def generate(self, question: str, contexts: Sequence[Chunk]) -> Answer:
        with self._lock:
            self.calls += 1
        abstain = "plants" in question
        return Answer(
            question=question,
            text=ABSTAIN if abstain else f"Answer about {contexts[0].doc_id} [1] [9].",
            context_ids=[c.id for c in contexts],
            cited_ids=[] if abstain else [contexts[0].id],
            invalid_citations=[] if abstain else [9],
            abstained=abstain,
            provider="fake",
            model="m",
            prompt_version="v1",
            prompt_tokens=10,
            completion_tokens=5,
            latency_s=0.5,
        )


class FakeJudge:
    def __init__(self) -> None:
        self.calls = 0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "fake-judge"

    def judge(self, answer: Answer, contexts: Sequence[Chunk]) -> Judgement:
        with self._lock:
            self.calls += 1
        return Judgement(
            question=answer.question,
            faithfulness=None if answer.abstained else 1.0,
            relevance=0.0 if answer.abstained else 1.0,
            judge=self.name,
            prompt_version="v1",
            prompt_tokens=20,
            completion_tokens=3,
        )


# --- config -------------------------------------------------------------------


def test_default_pipelines_are_the_full_grid(tmp_path: Path) -> None:
    cfg = _config(tmp_path, generators=[{"name": "a", "model": "m"}, {"name": "b", "model": "m"}])
    assert [p.name for p in cfg.resolved_pipelines] == [
        "bm25 -> a",
        "bm25 -> b",
        "hashing -> a",
        "hashing -> b",
    ]


@pytest.mark.parametrize(
    "overrides",
    [
        {"pipelines": [{"retriever": "nope", "generator": "fake"}]},
        {"pipelines": [{"retriever": "bm25", "generator": "nope"}]},
        {"pipelines": [{"retriever": "bm25", "generator": "fake"}] * 2},
        {"generators": [{"name": "g", "model": "m"}, {"name": "g", "model": "x"}]},
        {"question_template": "no placeholder"},
        {"top_k": 0},
        {"retrievers": [{"type": "hybrid", "name": "h", "components": ["bm25"]}]},
    ],
)
def test_invalid_configs(tmp_path: Path, overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        _config(tmp_path, **overrides)


def test_question_template_and_dataset_defaults(tmp_path: Path) -> None:
    assert _config(tmp_path).question("  Why? ") == "Why?"
    custom = _config(tmp_path, question_template="Q: {query}")
    assert custom.question("Why?") == "Q: Why?"
    scifact = _config(tmp_path, dataset={"name": "scifact"})
    assert "Claim: Aspirin cures colds." in scifact.question("Aspirin cures colds.")


def test_config_hash_ignores_paths_and_workers(tmp_path: Path) -> None:
    base = _config(tmp_path)
    moved = _config(tmp_path / "x", workers=4)
    assert base.config_hash() == moved.config_hash()
    assert base.config_hash() != _config(tmp_path, top_k=3).config_hash()
    assert base.config_hash() != _config(tmp_path, question_template="Q: {query}").config_hash()


# --- cache --------------------------------------------------------------------


def test_json_cache_roundtrip_and_disabled(tmp_path: Path) -> None:
    key = cache_key({"b": 1, "a": [1, 2]})
    assert key == cache_key({"a": [1, 2], "b": 1})  # key order does not matter
    cache = JsonCache(tmp_path)
    assert cache.get("answers", key) is None
    cache.put("answers", key, {"text": "hi"})
    assert cache.get("answers", key) == {"text": "hi"}
    assert not list(tmp_path.rglob("*.tmp"))
    off = JsonCache(None)
    off.put("answers", key, {"text": "hi"})
    assert off.get("answers", key) is None


# --- summaries ----------------------------------------------------------------


def _answer(abstained: bool, cited: bool = True, latency: float = 1.0) -> Answer:
    return Answer(
        question="q",
        text=ABSTAIN if abstained else "x [1]",
        context_ids=["c1"],
        cited_ids=["c1"] if cited and not abstained else [],
        abstained=abstained,
        provider="p",
        model="m",
        prompt_version="v1",
        latency_s=latency,
        finish_reason="length" if not cited else "stop",
    )


def test_summarize_answers_hand_computed() -> None:
    answers = [_answer(False), _answer(False, cited=False, latency=3.0), _answer(True)]
    s = summarize_answers(answers)
    assert s["abstention_rate"] == pytest.approx(1 / 3)
    assert s["cited_rate"] == pytest.approx(1 / 2)  # over the two non-abstained answers
    assert s["mean_latency_s"] == pytest.approx(5 / 3)
    assert s["truncated"] == 1
    assert summarize_answers([])["abstention_rate"] is None


def test_summarize_judgements_separates_answered_relevance() -> None:
    answers = [_answer(False), _answer(True)]
    judgements = [
        Judgement(question="q", faithfulness=0.5, relevance=1.0, judge="j", prompt_version="v1"),
        Judgement(question="q", relevance=0.0, judge="j", prompt_version="v1", errors=["x"]),
    ]
    s = summarize_judgements(answers, judgements)
    assert s["faithfulness"] == 0.5
    assert s["faithfulness_n"] == 1
    assert s["relevance"] == 0.5
    assert s["relevance_answered"] == 1.0
    assert s["judge_errors"] == 1


# --- runner -------------------------------------------------------------------


def test_run_experiment_end_to_end_and_cached(tmp_path: Path) -> None:
    cfg = _config(tmp_path, judge={"model": "j"}, workers=2)
    gen, judge = FakeGenerator(), FakeJudge()
    report = run_experiment(cfg, lambda spec: gen, lambda spec: judge, log=lambda msg: None)

    assert [s.name for s in report.summaries] == ["bm25 -> fake", "hashing -> fake"]
    assert gen.calls == 10  # 5 queries x 2 pipelines
    assert judge.calls == 10
    bm25 = report.summaries[0]
    assert bm25.answers["abstention_rate"] == pytest.approx(1 / 5)  # the plants question
    assert bm25.answers["invalid_citations"] == 4
    assert bm25.judge is not None
    assert bm25.judge["relevance"] == pytest.approx(4 / 5)
    assert bm25.judge["relevance_answered"] == 1.0
    assert 0.0 < bm25.retrieval["ndcg@2"] <= 1.0
    assert "recall@2" in bm25.retrieval

    directory = write_report(report)
    assert directory == run_directory(cfg)
    assert directory.name == f"exp-{cfg.config_hash()}"
    lines = (directory / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    first = json.loads(lines[0])
    assert first["pipeline"] == "bm25 -> fake"
    assert len(first["retrieved_doc_ids"]) <= 2
    summary = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    assert summary["config_hash"] == cfg.config_hash()
    md = (directory / "results.md").read_text(encoding="utf-8")
    assert "| bm25 -> fake |" in md
    assert "relevance (answered)" in md

    # a second run is served from the answer and judgement caches
    gen2, judge2 = FakeGenerator(), FakeJudge()
    again = run_experiment(cfg, lambda spec: gen2, lambda spec: judge2, log=lambda msg: None)
    assert gen2.calls == 0
    assert judge2.calls == 0
    assert again.summaries[0].answers == bm25.answers


def test_judgement_cache_is_keyed_by_the_effective_judge_prompt(tmp_path: Path) -> None:
    def judge_calls(judge: dict[str, Any]) -> int:
        cfg = _config(tmp_path, pipelines=[{"retriever": "bm25", "generator": "fake"}], judge=judge)
        fake = FakeJudge()
        run_experiment(cfg, lambda spec: FakeGenerator(), lambda spec: fake, log=lambda msg: None)
        return fake.calls

    assert judge_calls({"model": "j", "params": {"prompt_version": "v1"}}) == 5
    # the default (v2) is not served the v1 judgements; naming v2 explicitly shares its cache
    assert judge_calls({"model": "j"}) == 5
    assert judge_calls({"model": "j", "params": {"prompt_version": "v2"}}) == 0
    assert judge_calls({"model": "j", "params": {"prompt_version": "v1"}}) == 0


def test_judge_params_keep_the_version_free_key_for_v1() -> None:
    assert _judge_params(JudgeConfig(model="j")) == {"prompt_version": "v2"}
    assert _judge_params(JudgeConfig(model="j", params={"prompt_version": "v1"})) == {}
    keep = {"prompt_version": "v2", "max_tokens": 9}
    assert _judge_params(JudgeConfig(model="j", params=keep)) == keep


def test_cached_answers_get_the_current_abstention_flag(tmp_path: Path) -> None:
    cfg = _config(tmp_path, pipelines=[{"retriever": "bm25", "generator": "fake"}])
    run_experiment(cfg, lambda spec: FakeGenerator(), log=lambda msg: None)
    # rewrite the cache as an older detector would have: flags inverted
    paths = list((tmp_path / "cache" / "answers").rglob("*.json"))
    assert len(paths) == 5
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["abstained"] = not data["abstained"]
        path.write_text(json.dumps(data), encoding="utf-8")
    gen = FakeGenerator()
    report = run_experiment(cfg, lambda spec: gen, log=lambda msg: None)
    assert gen.calls == 0
    assert report.summaries[0].answers["abstention_rate"] == pytest.approx(1 / 5)
    assert [r.answer.abstained for r in report.records].count(True) == 1


def test_missing_key_skips_generator_and_judge(tmp_path: Path) -> None:
    cfg = _config(
        tmp_path,
        generators=[{"name": "ok", "model": "m"}, {"name": "nokey", "model": "m"}],
        pipelines=[
            {"retriever": "bm25", "generator": "ok"},
            {"retriever": "bm25", "generator": "nokey"},
        ],
        judge={"model": "j"},
        cache_dir=None,
    )

    def gen_factory(spec: GeneratorConfig) -> FakeGenerator:
        if spec.name == "nokey":
            raise MissingAPIKeyError("KEY is not set")
        return FakeGenerator()

    def judge_factory(spec: JudgeConfig) -> FakeJudge:
        raise MissingAPIKeyError("JUDGE_KEY is not set")

    report = run_experiment(cfg, gen_factory, judge_factory, log=lambda msg: None)
    assert [s.name for s in report.summaries] == ["bm25 -> ok"]
    assert report.summaries[0].judge is None
    assert set(report.skipped) == {"nokey", "judge"}
    md = report.to_markdown()
    assert "faithfulness" not in md
    assert "Skipped `nokey`" in md


def test_cli_run_reuses_results_of_the_same_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import rag_lab.experiment.runner as runner_module

    calls: list[int] = []
    original = runner_module.run_experiment

    def counting(cfg: ExperimentConfig, *args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(cfg, lambda spec: FakeGenerator(), log=lambda msg: None)

    monkeypatch.setattr("rag_lab.experiment.run_experiment", counting)
    config = tmp_path / "exp.yaml"
    data = _config(tmp_path).model_dump(mode="json")
    config.write_text(json.dumps(data), encoding="utf-8")  # JSON is valid YAML

    from rag_lab.cli import app

    first = CliRunner().invoke(app, ["run", "--config", str(config), "--limit", "2"])
    assert first.exit_code == 0, first.output
    assert "written to" in first.output
    second = CliRunner().invoke(app, ["run", "--config", str(config), "--limit", "2"])
    assert second.exit_code == 0, second.output
    assert "cached run" in second.output
    forced = CliRunner().invoke(app, ["run", "--config", str(config), "--limit", "2", "--force"])
    assert forced.exit_code == 0, forced.output
    assert len(calls) == 2


# --- significance ---------------------------------------------------------------


def test_significance_config_validation(tmp_path: Path) -> None:
    ok = _config(tmp_path, judge={"model": "j"}, significance={"baseline": "bm25 -> fake"})
    assert ok.significance is not None
    assert ok.significance.metrics == ["faithfulness", "relevance", "answered"]
    with pytest.raises(ValidationError, match="not a pipeline"):
        _config(tmp_path, judge={"model": "j"}, significance={"baseline": "nope"})
    with pytest.raises(ValidationError, match="unknown answer metrics"):
        _config(
            tmp_path,
            judge={"model": "j"},
            significance={"baseline": "bm25 -> fake", "metrics": ["bleu"]},
        )
    with pytest.raises(ValidationError, match="need a judge"):
        _config(tmp_path, significance={"baseline": "bm25 -> fake"})
    # the answer rate needs no judge
    _config(tmp_path, significance={"baseline": "bm25 -> fake", "metrics": ["answered"]})


def test_compare_scores_pairs_only_queries_scored_for_both() -> None:
    from rag_lab.eval.significance import compare_scores

    scores: dict[str, dict[str, float | None]] = {
        "base": {"a": 0.0, "b": 0.5, "c": None, "d": 1.0},
        "sys": {"a": 1.0, "b": 1.0, "c": 1.0},  # d missing, c unscored in base
        "empty": {"c": 1.0},
    }
    [c] = compare_scores(scores, "base", "relevance", resamples=200)
    assert (c.system, c.queries) == ("sys", 2)
    assert c.baseline_mean == pytest.approx(0.25)
    assert c.delta == pytest.approx(0.75)
    assert 0.0 < c.p_value <= 1.0
    with pytest.raises(KeyError):
        compare_scores(scores, "nope", "relevance")


def test_run_experiment_reports_answer_significance(tmp_path: Path) -> None:
    cfg = _config(
        tmp_path,
        judge={"model": "j"},
        cache_dir=None,
        significance={"baseline": "bm25 -> fake", "resamples": 100},
    )
    report = run_experiment(
        cfg, lambda spec: FakeGenerator(), lambda spec: FakeJudge(), log=lambda msg: None
    )
    assert [(c.system, c.metric) for c in report.comparisons] == [
        ("hashing -> fake", "faithfulness"),
        ("hashing -> fake", "relevance"),
        ("hashing -> fake", "answered"),
    ]
    answered = report.comparisons[2]
    assert answered.queries == 5
    assert answered.delta == 0.0  # the fake abstains on the same question in both pipelines
    assert report.comparisons[0].queries == 4  # faithfulness: abstentions have none
    assert "Paired tests against `bm25 -> fake`" in report.to_markdown()
    assert len(report.to_json()["significance"]) == 3


# --- agent pipelines ------------------------------------------------------------


class RuleChat:
    """Plans one extra search and finds every checked citation supported."""

    def __init__(self) -> None:
        self.calls = 0
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return "fake/chat"

    def complete(self, messages: list[dict[str, str]]) -> ChatReply:
        with self._lock:
            self.calls += 1
        prompt = messages[-1]["content"]
        if prompt.startswith("Break the question"):
            reply: dict[str, Any] = {"queries": ["energy in cells"]}
        elif prompt.startswith("Check the citations"):
            reply = {"checks": [{"statement": 1, "passage": 1, "supported": True}]}
        else:
            reply = {"sufficient": True}
        return ChatReply(text=json.dumps(reply), prompt_tokens=10, completion_tokens=2)


AGENT_PIPELINES = [
    {"retriever": "bm25", "generator": "fake"},
    {"retriever": "bm25", "generator": "fake", "agent": {"max_rounds": 1, "max_contexts": 2}},
]


def test_agent_pipeline_config(tmp_path: Path) -> None:
    cfg = _config(tmp_path, pipelines=AGENT_PIPELINES)
    assert [p.name for p in cfg.resolved_pipelines] == ["bm25 -> fake", "bm25 -> fake (agent)"]
    assert cfg.resolved_pipelines[1].chat_generator == "fake"
    labelled = {**AGENT_PIPELINES[1], "label": "agentic"}
    assert _config(tmp_path, pipelines=[labelled]).resolved_pipelines[0].name == "agentic"
    assert cfg.config_hash() != _config(tmp_path).config_hash()
    bad: list[tuple[dict[str, Any], str]] = [
        ({"retriever": "bm25", "generator": "fake", "chat": "fake"}, "has no agent"),
        ({**AGENT_PIPELINES[1], "chat": "nope"}, "not a defined generator"),
        ({"retriever": "bm25", "generator": "fake", "agent": {}}, "must equal top_k"),
        ({**AGENT_PIPELINES[1], "agent": {"max_contexts": 2, "bogus": 1}}, "bogus"),
    ]
    for pipe, match in bad:
        with pytest.raises(ValidationError, match=match):
            _config(tmp_path, pipelines=[pipe])


def test_agent_pipeline_runs_judged_cached_and_traced(tmp_path: Path) -> None:
    cfg = _config(
        tmp_path,
        pipelines=AGENT_PIPELINES,
        judge={"model": "j"},
        workers=2,
        significance={"baseline": "bm25 -> fake", "resamples": 50},
    )
    gen, judge, chat = FakeGenerator(), FakeJudge(), RuleChat()
    report = run_experiment(
        cfg, lambda spec: gen, lambda spec: judge, log=lambda msg: None, chat_factory=lambda s: chat
    )
    plain, agent = report.summaries
    assert plain.agent is None
    assert plain.cost["mean_llm_calls"] == 1.0
    assert plain.cost["mean_tokens"] == 15.0
    assert plain.cost["mean_latency_s"] == pytest.approx(0.5)
    # decompose + answer + verify; the abstained plants answer is not verified
    assert agent.cost["mean_llm_calls"] == pytest.approx((3 * 4 + 2) / 5)
    assert agent.cost["mean_searches"] == 2.0
    assert chat.calls == 5 + 4
    assert all(r.judgement is not None for r in report.records)
    # an agent answer from the same passages as the plain one reuses its judgement
    assert 5 < judge.calls <= 10
    assert agent.agent is not None
    assert agent.agent["stop_reasons"] == {"max_rounds": 5}
    assert agent.agent["supported_citation_rate"] == 1.0
    assert agent.agent["step_errors"] == 0
    assert agent.answers["abstention_rate"] == pytest.approx(1 / 5)
    assert agent.judge is not None
    assert agent.judge["relevance"] == pytest.approx(4 / 5)
    assert 0.0 < agent.retrieval["ndcg@2"] <= 1.0
    assert [c.system for c in report.comparisons] == ["bm25 -> fake (agent)"] * 3

    directory = write_report(report)
    md = (directory / "results.md").read_text(encoding="utf-8")
    assert "| agent pipeline |" in md
    assert "| bm25 -> fake (agent) | 2.0 | 1.00 | 0 | max_rounds 5 |" in md
    traces = (directory / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(traces) == 5
    row = json.loads(traces[0])
    assert row["pipeline"] == "bm25 -> fake (agent)"
    assert [s["kind"] for s in row["trace"]["steps"]][:3] == ["decompose", "retrieve", "retrieve"]
    with (directory / "answers.jsonl").open(encoding="utf-8") as fh:
        answers = [json.loads(line) for line in fh]
    assert answers[5]["agent"]["llm_calls"] in (2, 3)
    assert "agent" not in answers[0]

    # a second run is served from the caches: no generator, chat or judge calls
    gen2, judge2, chat2 = FakeGenerator(), FakeJudge(), RuleChat()
    again = run_experiment(
        cfg,
        lambda spec: gen2,
        lambda spec: judge2,
        log=lambda msg: None,
        chat_factory=lambda s: chat2,
    )
    assert (gen2.calls, judge2.calls, chat2.calls) == (0, 0, 0)
    assert again.summaries[1].answers == agent.answers
    assert again.summaries[1].cost == agent.cost


def test_agent_pipeline_without_chat_key_is_skipped(tmp_path: Path) -> None:
    cfg = _config(tmp_path, pipelines=AGENT_PIPELINES, cache_dir=None)

    def no_key(spec: GeneratorConfig) -> RuleChat:
        raise MissingAPIKeyError("KEY is not set")

    report = run_experiment(
        cfg, lambda spec: FakeGenerator(), log=lambda msg: None, chat_factory=no_key
    )
    assert [s.name for s in report.summaries] == ["bm25 -> fake"]
    assert "bm25 -> fake (agent)" in report.skipped
