from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rag_lab.env import MissingAPIKeyError
from rag_lab.generate import (
    OpenAICompatibleGenerator,
    answer,
    available_providers,
    configured_providers,
    get_generator,
)
from rag_lab.generate.prompt import (
    ABSTAIN_TEXT,
    build_messages,
    format_context,
    is_abstention,
    load_system_prompt,
    parse_citations,
    strip_reasoning,
)
from rag_lab.models import Chunk, RetrievedChunk


def _chunks(n: int) -> list[Chunk]:
    return [Chunk(id=f"c{i}", doc_id=f"d{i}", text=f"passage {i}", position=0) for i in range(n)]


# --- prompt -----------------------------------------------------------------


def test_system_prompt_is_versioned() -> None:
    assert ABSTAIN_TEXT in load_system_prompt("v1")
    v2 = load_system_prompt("v2")
    assert ABSTAIN_TEXT in v2  # is_abstention still recognises v2 abstentions
    assert "contradict" in v2
    v3 = load_system_prompt("v3")
    assert ABSTAIN_TEXT in v3
    assert "inferred" in v3 or "follows directly" in v3
    with pytest.raises(ValueError, match="unknown prompt version"):
        load_system_prompt("v999")
    with pytest.raises(ValueError, match="look like"):
        load_system_prompt("../secrets")


def test_format_context_numbers_collapses_whitespace_and_truncates() -> None:
    chunks = [
        Chunk(id="a", doc_id="d", text="first\n\n  passage", position=0),
        Chunk(id="b", doc_id="d", text="x" * 50, position=1),
    ]
    out = format_context(chunks, max_chars=10)
    assert out == "[1] first pass ...\n\n[2] xxxxxxxxxx ..."
    assert format_context(chunks).startswith("[1] first passage\n\n[2] " + "x" * 50)
    with pytest.raises(ValueError):
        format_context(chunks, max_chars=0)


def test_build_messages() -> None:
    messages = build_messages("  why?  ", _chunks(2))
    assert [m["role"] for m in messages] == ["system", "user"]
    assert messages[0]["content"] == load_system_prompt("v1")
    assert messages[1]["content"].endswith("Question: why?")
    assert "[2] passage 1" in messages[1]["content"]
    assert "(no passages)" in build_messages("q", [])[1]["content"]


@pytest.mark.parametrize(
    ("text", "valid", "invalid"),
    [
        ("No citations.", [], []),
        ("A [2]. B [1][3]. C [2].", [2, 1, 3], []),
        ("A [1, 3] and [3,2].", [1, 3, 2], []),
        ("A [0] B [4] C [4] D [1].", [1], [0, 4]),
        ("Ignore [1-2], [a] and [ 1 ].", [], []),
        # gpt-oss style lenticular brackets and fullwidth square brackets
        (f"A {chr(0x3010)}2{chr(0x3011)}{chr(0x3010)}1, 5{chr(0x3011)}.", [2, 1], [5]),
        (f"B {chr(0xFF3B)}3{chr(0xFF3D)}.", [3], []),
    ],
)
def test_parse_citations(text: str, valid: list[int], invalid: list[int]) -> None:
    assert parse_citations(text, 3) == (valid, invalid)


def test_strip_reasoning() -> None:
    assert strip_reasoning("<think>hmm [9]\nok</think>\n Answer [1].") == "Answer [1]."
    assert strip_reasoning("<think>never closed") == ""
    assert strip_reasoning("  plain  ") == "plain"


def test_is_abstention() -> None:
    assert is_abstention(ABSTAIN_TEXT)
    curly = "I don" + chr(0x2019) + "t know based on the provided  context"
    assert is_abstention(curly)
    assert not is_abstention("Yes [1]. I don't know the rest.")


# --- generator with a fake client ------------------------------------------


class _FakeCompletions:
    def __init__(self, content: str | None, finish_reason: str = "stop") -> None:
        self.content = content
        self.finish_reason = finish_reason
        self.requests: list[dict[str, Any]] = []

    def create(self, **kwargs: Any) -> SimpleNamespace:
        self.requests.append(kwargs)
        message = SimpleNamespace(content=self.content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason=self.finish_reason)],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=15),
        )


def _generator(fake: _FakeCompletions, **kwargs: Any) -> OpenAICompatibleGenerator:
    client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
    return OpenAICompatibleGenerator("m", provider="groq", client=client, **kwargs)


def test_generate_maps_citations_to_chunk_ids() -> None:
    fake = _FakeCompletions("<think>[1]</think>Rates rose [3]. Also [1][7].")
    gen = _generator(fake, extra_body={"reasoning_effort": "low"})
    out = gen.generate("q?", _chunks(3))
    assert out.text == "Rates rose [3]. Also [1][7]."
    assert out.context_ids == ["c0", "c1", "c2"]
    assert out.cited_ids == ["c2", "c0"]
    assert out.invalid_citations == [7]
    assert not out.abstained
    assert (out.prompt_tokens, out.completion_tokens) == (120, 15)
    assert out.finish_reason == "stop"
    assert (out.provider, out.model, out.prompt_version) == ("groq", "m", "v1")
    assert gen.name == "groq/m"

    request = fake.requests[0]
    assert request["model"] == "m"
    assert request["temperature"] == 0.0
    assert request["seed"] == 0
    assert request["extra_body"] == {"reasoning_effort": "low"}
    assert request["messages"][0]["role"] == "system"


def test_generate_handles_empty_content_and_no_seed() -> None:
    fake = _FakeCompletions(None, finish_reason="length")
    out = _generator(fake, seed=None).generate("q?", _chunks(1))
    assert out.text == ""
    assert out.cited_ids == []
    assert out.finish_reason == "length"
    assert "seed" not in fake.requests[0]
    assert "extra_body" not in fake.requests[0]


def test_generate_detects_abstention() -> None:
    out = _generator(_FakeCompletions(ABSTAIN_TEXT)).generate("q?", _chunks(2))
    assert out.abstained


def test_answer_retrieves_then_generates() -> None:
    class _Retriever:
        def search(self, query: str, k: int = 10) -> list[RetrievedChunk]:
            return [
                RetrievedChunk(chunk=c, score=1.0 / (i + 1), rank=i + 1)
                for i, c in enumerate(_chunks(k))
            ]

    fake = _FakeCompletions("Yes [2].")
    out = answer(_Retriever(), _generator(fake), "q?", k=2)
    assert out.context_ids == ["c0", "c1"]
    assert out.cited_ids == ["c1"]


def test_constructor_validation() -> None:
    client = SimpleNamespace()
    with pytest.raises(KeyError, match="unknown provider"):
        OpenAICompatibleGenerator("m", provider="nope", client=client)
    with pytest.raises(ValueError):
        OpenAICompatibleGenerator("m", max_tokens=0, client=client)
    with pytest.raises(ValueError):
        OpenAICompatibleGenerator("m", prompt_version="v999", client=client)


# --- registry and keys -------------------------------------------------------


def test_providers_without_key_are_skipped(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert available_providers() == ["groq", "openai", "vllm"]
    assert configured_providers() == ["vllm"]
    with pytest.raises(MissingAPIKeyError):
        get_generator("groq", "openai/gpt-oss-20b")
    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    assert configured_providers() == ["groq", "vllm"]
    gen = get_generator("groq", "openai/gpt-oss-20b")
    assert gen.name == "groq/openai/gpt-oss-20b"


def test_vllm_needs_no_key_and_base_url_is_overridable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    gen = OpenAICompatibleGenerator(
        "Qwen/Qwen2.5-7B-Instruct", provider="vllm", base_url="http://localhost:8123/v1"
    )
    assert str(gen._client.base_url).rstrip("/") == "http://localhost:8123/v1"


# --- real APIs ---------------------------------------------------------------


@pytest.mark.integration
def test_groq_answers_with_citations() -> None:
    if "groq" not in configured_providers():
        pytest.skip("GROQ_API_KEY not configured")
    contexts = [
        Chunk(id="x", doc_id="d1", text="The Eiffel Tower is in Paris.", position=0),
        Chunk(id="y", doc_id="d2", text="Bananas are rich in potassium.", position=0),
    ]
    gen = get_generator("groq", "openai/gpt-oss-20b", extra_body={"reasoning_effort": "low"})
    out = gen.generate("Which city is the Eiffel Tower in?", contexts)
    assert "Paris" in out.text
    assert out.cited_ids == ["x"]
    assert out.invalid_citations == []
