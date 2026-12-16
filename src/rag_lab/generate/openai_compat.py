"""One generator for every OpenAI-compatible chat API: OpenAI, Groq and a local vLLM server."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from rag_lab.env import require_api_key
from rag_lab.generate.base import Answer
from rag_lab.generate.prompt import (
    DEFAULT_PROMPT_VERSION,
    build_messages,
    is_abstention,
    load_system_prompt,
    parse_citations,
    strip_reasoning,
)
from rag_lab.generate.retry import call_with_retries
from rag_lab.models import Chunk


@dataclass(frozen=True)
class Provider:
    """Where a provider's API lives and which environment variable holds its key."""

    base_url: str | None
    key_env: str | None


PROVIDERS: dict[str, Provider] = {
    "openai": Provider(base_url=None, key_env="OPENAI_API_KEY"),
    "groq": Provider(base_url="https://api.groq.com/openai/v1", key_env="GROQ_API_KEY"),
    # `vllm serve <model>` listens here by default and accepts any key.
    "vllm": Provider(base_url="http://localhost:8000/v1", key_env=None),
}


def make_client(provider: str, base_url: str | None = None, timeout: float = 120.0) -> Any:
    """An ``openai.OpenAI`` client for ``provider`` with the client's own retries disabled.

    Raises :class:`rag_lab.env.MissingAPIKeyError` when the provider needs a
    key that is not configured. Retry with :func:`rag_lab.generate.retry.call_with_retries`.
    """
    if provider not in PROVIDERS:
        raise KeyError(f"unknown provider {provider!r}; available: {sorted(PROVIDERS)}")
    from openai import OpenAI

    spec = PROVIDERS[provider]
    key = require_api_key(spec.key_env) if spec.key_env else "EMPTY"
    return OpenAI(api_key=key, base_url=base_url or spec.base_url, max_retries=0, timeout=timeout)


def transient_errors() -> tuple[type[BaseException], ...]:
    """``openai`` exceptions worth retrying: rate limits, connection errors and 5xx."""
    import openai

    return (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)


class OpenAICompatibleGenerator:
    """Answers questions through ``chat.completions`` on any OpenAI-compatible endpoint.

    Construction raises :class:`rag_lab.env.MissingAPIKeyError` when the
    provider needs a key that is not configured, so callers can skip it.
    Rate limits, connection errors and 5xx responses are retried here rather
    than inside the ``openai`` client, so ``Answer.latency_s`` measures the
    successful request alone and back-off is reported separately.
    """

    def __init__(
        self,
        model: str,
        provider: str = "groq",
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        seed: int | None = 0,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        max_context_chars: int | None = 2000,
        extra_body: dict[str, Any] | None = None,
        max_retries: int = 8,
        timeout: float = 120.0,
        client: Any | None = None,
        retry_on: tuple[type[BaseException], ...] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the generator; ``client`` may inject an ``openai.OpenAI``-like object."""
        if provider not in PROVIDERS:
            raise KeyError(f"unknown provider {provider!r}; available: {sorted(PROVIDERS)}")
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        load_system_prompt(prompt_version)  # fail fast on an unknown version
        self.model = model
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.prompt_version = prompt_version
        self.max_context_chars = max_context_chars
        self.extra_body = dict(extra_body or {})
        self.max_retries = max_retries
        self._sleep = sleep
        self._retry_on = retry_on if retry_on is not None else transient_errors()
        self._client = client if client is not None else make_client(provider, base_url, timeout)

    @property
    def name(self) -> str:
        """``provider/model``, for example ``groq/openai/gpt-oss-20b``."""
        return f"{self.provider}/{self.model}"

    def generate(self, question: str, contexts: Sequence[Chunk]) -> Answer:
        """Answer ``question`` from ``contexts`` with one chat completion."""
        messages = build_messages(question, contexts, self.prompt_version, self.max_context_chars)
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None:
            request["seed"] = self.seed
        if self.extra_body:
            request["extra_body"] = self.extra_body

        response, stats = call_with_retries(
            lambda: self._client.chat.completions.create(**request),
            retry_on=self._retry_on,
            max_retries=self.max_retries,
            sleep=self._sleep,
        )

        choice = response.choices[0]
        text = strip_reasoning(choice.message.content or "")
        valid, invalid = parse_citations(text, len(contexts))
        usage = getattr(response, "usage", None)
        return Answer(
            question=question,
            text=text,
            context_ids=[c.id for c in contexts],
            cited_ids=[contexts[i - 1].id for i in valid],
            invalid_citations=invalid,
            abstained=is_abstention(text),
            provider=self.provider,
            model=self.model,
            prompt_version=self.prompt_version,
            prompt_tokens=getattr(usage, "prompt_tokens", None),
            completion_tokens=getattr(usage, "completion_tokens", None),
            latency_s=stats.latency_s,
            retries=stats.retries,
            retry_wait_s=stats.wait_s,
            finish_reason=getattr(choice, "finish_reason", None),
        )
