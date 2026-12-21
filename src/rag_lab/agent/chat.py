"""A minimal chat-model interface for the agent's planning and checking calls."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, Protocol

from pydantic import BaseModel, Field

from rag_lab.generate.openai_compat import PROVIDERS, make_client, transient_errors
from rag_lab.generate.prompt import strip_reasoning
from rag_lab.generate.retry import call_with_retries


class ChatReply(BaseModel):
    """The text of one completion and what it cost."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = Field(default=0.0, ge=0.0)


class ChatModel(Protocol):
    """Anything that answers a list of chat messages with one reply."""

    @property
    def name(self) -> str:
        """Stable identifier of provider and model."""
        ...

    def complete(self, messages: list[dict[str, str]]) -> ChatReply:
        """Return the model's reply to ``messages``."""
        ...


class OpenAICompatibleChat:
    """:class:`ChatModel` over ``chat.completions`` on OpenAI, Groq or a local vLLM server.

    Construction raises :class:`rag_lab.env.MissingAPIKeyError` when the provider
    needs a key that is not configured. Transient errors are retried with back-off.
    """

    def __init__(
        self,
        model: str,
        provider: str = "vllm",
        base_url: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        seed: int | None = 0,
        json_mode: bool = True,
        extra_body: dict[str, Any] | None = None,
        max_retries: int = 8,
        timeout: float = 120.0,
        client: Any | None = None,
        retry_on: tuple[type[BaseException], ...] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        """Create the model; ``client`` may inject an ``openai.OpenAI``-like object."""
        if provider not in PROVIDERS:
            raise KeyError(f"unknown provider {provider!r}; available: {sorted(PROVIDERS)}")
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        self.model = model
        self.provider = provider
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.seed = seed
        self.json_mode = json_mode
        self.extra_body = dict(extra_body or {})
        self.max_retries = max_retries
        self._sleep = sleep
        self._retry_on = retry_on if retry_on is not None else transient_errors()
        self._client = client if client is not None else make_client(provider, base_url, timeout)

    @property
    def name(self) -> str:
        """``provider/model``."""
        return f"{self.provider}/{self.model}"

    def complete(self, messages: list[dict[str, str]]) -> ChatReply:
        """One chat completion with retries; reasoning blocks are removed from the text."""
        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.seed is not None:
            request["seed"] = self.seed
        if self.json_mode:
            request["response_format"] = {"type": "json_object"}
        if self.extra_body:
            request["extra_body"] = self.extra_body
        response, stats = call_with_retries(
            lambda: self._client.chat.completions.create(**request),
            retry_on=self._retry_on,
            max_retries=self.max_retries,
            sleep=self._sleep,
        )
        usage = getattr(response, "usage", None)
        return ChatReply(
            text=strip_reasoning(response.choices[0].message.content or ""),
            prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=stats.latency_s,
        )
