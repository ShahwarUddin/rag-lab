"""Generators: answer a question from retrieved chunks, with numbered citations.

The ``openai`` client is imported only when a generator is constructed.
"""

from __future__ import annotations

from typing import Any

from rag_lab.env import get_api_key
from rag_lab.generate.base import Answer, Generator
from rag_lab.generate.openai_compat import PROVIDERS, OpenAICompatibleGenerator
from rag_lab.generate.prompt import build_messages, parse_citations
from rag_lab.index.base import Retriever


def available_providers() -> list[str]:
    """Provider names accepted by :func:`get_generator`."""
    return sorted(PROVIDERS)


def configured_providers() -> list[str]:
    """Providers whose API key is set (a local vLLM server needs none)."""
    return [
        name
        for name, spec in sorted(PROVIDERS.items())
        if spec.key_env is None or get_api_key(spec.key_env) is not None
    ]


def get_generator(provider: str, model: str, **params: Any) -> Generator:
    """Build a generator for ``model`` served by ``provider`` (``openai``, ``groq``, ``vllm``)."""
    return OpenAICompatibleGenerator(model=model, provider=provider, **params)


def answer(retriever: Retriever, generator: Generator, question: str, k: int = 5) -> Answer:
    """Retrieve the top ``k`` chunks for ``question`` and answer from them."""
    hits = retriever.search(question, k=k)
    return generator.generate(question, [h.chunk for h in hits])


__all__ = [
    "Answer",
    "Generator",
    "OpenAICompatibleGenerator",
    "answer",
    "available_providers",
    "build_messages",
    "configured_providers",
    "get_generator",
    "parse_citations",
]
