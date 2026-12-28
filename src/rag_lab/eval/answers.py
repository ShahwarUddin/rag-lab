"""Answer-quality metrics: exact match and token F1 against gold answers, and an LLM judge.

The judge scores two things per answer, each with its own versioned prompt
under ``prompts/``:

* **faithfulness**: the share of the answer's factual claims that the context
  passages support (``None`` when the answer makes no claim, e.g. an abstention);
* **answer relevance**: a 1-5 rating of how directly the answer addresses the
  question, rescaled to 0-1.

Faithfulness prompt ``v2`` also shows the question and asks for each statement's
stance (asserted or rejected by the answer) separately from what the passages
say, because ``v1`` judges listed claims that an answer refutes as the answer's
own unsupported claims. Relevance prompt ``v2`` is identical to ``v1``. ``v2`` is
the default (:data:`DEFAULT_JUDGE_PROMPT_VERSION`); ``v1`` stays selectable so that
earlier runs can be reproduced.
"""

from __future__ import annotations

import json
import re
import statistics
import string
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from functools import cache
from importlib import resources
from typing import Any, Literal

from pydantic import BaseModel, Field

from rag_lab.generate.base import Answer
from rag_lab.generate.openai_compat import make_client, transient_errors
from rag_lab.generate.prompt import format_context, remove_citations
from rag_lab.generate.retry import call_with_retries
from rag_lab.models import Chunk

DEFAULT_JUDGE_PROMPT_VERSION = "v2"
JUDGE_SYSTEM = "You are a careful, strict evaluator. Reply with JSON only."
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans("", "", string.punctuation)

# --- lexical metrics --------------------------------------------------------


def normalize_answer(text: str) -> str:
    """SQuAD-style normalisation: drop citations, lowercase, punctuation, articles, extra spaces."""
    text = remove_citations(text).lower().translate(_PUNCT)
    return " ".join(_ARTICLES_RE.sub(" ", text).split())


def exact_match(prediction: str, golds: Sequence[str]) -> float:
    """1.0 if the normalised prediction equals any normalised gold answer, else 0.0."""
    if not golds:
        raise ValueError("exact_match needs at least one gold answer")
    pred = normalize_answer(prediction)
    return float(any(pred == normalize_answer(g) for g in golds))


def token_f1(prediction: str, golds: Sequence[str]) -> float:
    """Best token-overlap F1 between the prediction and any gold answer."""
    if not golds:
        raise ValueError("token_f1 needs at least one gold answer")
    pred = normalize_answer(prediction).split()
    best = 0.0
    for gold in golds:
        ref = normalize_answer(gold).split()
        if not pred or not ref:
            best = max(best, float(pred == ref))
            continue
        overlap = sum((Counter(pred) & Counter(ref)).values())
        if overlap:
            precision, recall = overlap / len(pred), overlap / len(ref)
            best = max(best, 2 * precision * recall / (precision + recall))
    return best


# --- judge --------------------------------------------------------------------


@cache
def load_judge_prompt(name: str, version: str = DEFAULT_JUDGE_PROMPT_VERSION) -> str:
    """Return the judge prompt template ``<name>_<version>.txt`` (``$``-placeholders)."""
    if name not in {"faithfulness", "relevance"} or not re.fullmatch(r"v\d+", version):
        raise ValueError(f"unknown judge prompt {name!r} {version!r}")
    path = resources.files("rag_lab.eval").joinpath("prompts", f"{name}_{version}.txt")
    if not path.is_file():
        raise ValueError(f"unknown judge prompt version {version!r} for {name!r}")
    return path.read_text(encoding="utf-8").strip()


def render(template: str, **values: str) -> str:
    """Fill ``$name`` placeholders; text in the values is never interpreted."""
    return string.Template(template).safe_substitute(values)


def parse_json_object(text: str) -> dict[str, Any]:
    """The first JSON object in ``text``, tolerating code fences and surrounding prose."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in judge reply")
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(obj, dict):
        raise ValueError("judge reply is not a JSON object")
    return obj


class ClaimVerdict(BaseModel):
    """One factual claim from an answer and whether the context supports it.

    Prompt ``v1`` asks the judge for ``supported`` directly. From ``v2`` on the
    judge reports whether the answer ``asserted`` or rejected the statement and
    what the ``passages`` say about it; ``supported`` is derived from the two, so
    that an answer correctly rejecting a claim the passages contradict counts as
    faithful.
    """

    claim: str
    supported: bool
    asserted: bool | None = None
    passages: Literal["support", "contradict", "silent"] | None = None

    @classmethod
    def from_reply(cls, raw: Any) -> ClaimVerdict:
        """Parse one claim of the judge reply, in either the v1 or the stance format."""
        if isinstance(raw, dict) and "passages" in raw:
            asserted = raw.get("asserted")
            if not isinstance(asserted, bool):
                raise ValueError(f"claim 'asserted' must be a boolean, got {asserted!r}")
            passages = raw["passages"]
            supported = passages == ("support" if asserted else "contradict")
            return cls.model_validate({**raw, "supported": supported})
        return cls.model_validate(raw)


class Judgement(BaseModel):
    """Judge scores for one answer; a score is ``None`` when it could not be computed."""

    question: str
    faithfulness: float | None = Field(default=None, ge=0.0, le=1.0)
    claims: list[ClaimVerdict] = Field(default_factory=list)
    relevance: float | None = Field(default=None, ge=0.0, le=1.0)
    relevance_reason: str | None = None
    errors: list[str] = Field(default_factory=list)
    judge: str
    prompt_version: str
    prompt_tokens: int = 0
    completion_tokens: int = 0


def parse_faithfulness(reply: dict[str, Any]) -> tuple[float | None, list[ClaimVerdict]]:
    """Faithfulness score and claim list from the judge's JSON reply."""
    raw = reply.get("claims")
    if not isinstance(raw, list):
        raise ValueError("faithfulness reply has no 'claims' list")
    claims = [ClaimVerdict.from_reply(c) for c in raw]
    if not claims:
        return None, []
    return sum(c.supported for c in claims) / len(claims), claims


def parse_relevance(reply: dict[str, Any]) -> tuple[float, str | None]:
    """Relevance rescaled from 1-5 to 0-1, and the judge's reason."""
    score = reply.get("score")
    if isinstance(score, bool) or not isinstance(score, int | float) or not 1 <= score <= 5:
        raise ValueError(f"relevance score must be a number in 1-5, got {score!r}")
    reason = reply.get("reason")
    return (float(score) - 1.0) / 4.0, reason if isinstance(reason, str) else None


class LLMJudge:
    """Scores answers with a chat model on an OpenAI-compatible API (Groq by default).

    Construction raises :class:`rag_lab.env.MissingAPIKeyError` when the
    provider's key is not configured. A malformed judge reply is recorded in
    ``Judgement.errors`` and leaves that score ``None``; it never raises.
    """

    def __init__(
        self,
        model: str = "openai/gpt-oss-120b",
        provider: str = "groq",
        base_url: str | None = None,
        prompt_version: str = DEFAULT_JUDGE_PROMPT_VERSION,
        max_tokens: int = 2048,
        max_context_chars: int | None = 2000,
        extra_body: dict[str, Any] | None = None,
        json_mode: bool = True,
        max_retries: int = 8,
        timeout: float = 120.0,
        client: Any | None = None,
        retry_on: tuple[type[BaseException], ...] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the judge; ``client`` may inject an ``openai.OpenAI``-like object."""
        self._faithfulness = load_judge_prompt("faithfulness", prompt_version)
        self._relevance = load_judge_prompt("relevance", prompt_version)
        self.model = model
        self.provider = provider
        self.prompt_version = prompt_version
        self.max_tokens = max_tokens
        self.max_context_chars = max_context_chars
        self.extra_body = dict(extra_body or {})
        self.json_mode = json_mode
        self.max_retries = max_retries
        self._sleep = sleep
        self._retry_on = retry_on if retry_on is not None else transient_errors()
        self._client = client if client is not None else make_client(provider, base_url, timeout)

    @property
    def name(self) -> str:
        """``provider/model`` of the judge."""
        return f"{self.provider}/{self.model}"

    def _ask(self, prompt: str) -> tuple[dict[str, Any], int, int]:
        request: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
        }
        if self.json_mode:
            request["response_format"] = {"type": "json_object"}
        if self.extra_body:
            request["extra_body"] = self.extra_body
        response, _ = call_with_retries(
            lambda: self._client.chat.completions.create(**request),
            retry_on=self._retry_on,
            max_retries=self.max_retries,
            sleep=self._sleep,
        )
        usage = getattr(response, "usage", None)
        tokens = (
            getattr(usage, "prompt_tokens", 0) or 0,
            getattr(usage, "completion_tokens", 0) or 0,
        )
        content = response.choices[0].message.content or ""
        return parse_json_object(content), *tokens

    def judge(self, answer: Answer, contexts: Sequence[Chunk]) -> Judgement:
        """Score ``answer`` against the ``contexts`` it was generated from.

        ``contexts`` must be the chunks shown to the generator, in prompt order.
        """
        if [c.id for c in contexts] != answer.context_ids:
            raise ValueError("contexts do not match answer.context_ids")
        result = Judgement(
            question=answer.question, judge=self.name, prompt_version=self.prompt_version
        )
        if not answer.text.strip():
            result.errors.append("empty answer")
            return result
        context = format_context(contexts, self.max_context_chars) or "(no passages)"
        steps: list[tuple[str, str, Callable[[dict[str, Any]], None]]] = [
            (
                "faithfulness",
                render(
                    self._faithfulness,
                    context=context,
                    question=answer.question,
                    answer=answer.text,
                ),
                lambda reply: self._set_faithfulness(result, reply),
            ),
            (
                "relevance",
                render(self._relevance, question=answer.question, answer=answer.text),
                lambda reply: self._set_relevance(result, reply),
            ),
        ]
        for name, prompt, apply in steps:
            try:
                reply, prompt_tokens, completion_tokens = self._ask(prompt)
                result.prompt_tokens += prompt_tokens
                result.completion_tokens += completion_tokens
                apply(reply)
            except (ValueError, TypeError) as exc:  # malformed reply; pydantic errors too
                result.errors.append(f"{name}: {exc}")
        return result

    @staticmethod
    def _set_faithfulness(result: Judgement, reply: dict[str, Any]) -> None:
        result.faithfulness, result.claims = parse_faithfulness(reply)

    @staticmethod
    def _set_relevance(result: Judgement, reply: dict[str, Any]) -> None:
        result.relevance, result.relevance_reason = parse_relevance(reply)


def summarize(judgements: Iterable[Judgement]) -> dict[str, float | int | None]:
    """Mean faithfulness and relevance over the answers where each could be scored."""
    items = list(judgements)
    faith = [j.faithfulness for j in items if j.faithfulness is not None]
    rel = [j.relevance for j in items if j.relevance is not None]
    return {
        "answers": len(items),
        "faithfulness": statistics.fmean(faith) if faith else None,
        "faithfulness_n": len(faith),
        "relevance": statistics.fmean(rel) if rel else None,
        "relevance_n": len(rel),
        "judge_errors": sum(len(j.errors) for j in items),
        "judge_prompt_tokens": sum(j.prompt_tokens for j in items),
        "judge_completion_tokens": sum(j.completion_tokens for j in items),
    }
