"""Agentic RAG: query decomposition, an iterative retrieve-read loop and citation checks.

Every step is logged in an :class:`AgentTrace`; see :mod:`rag_lab.agent.loop`.
"""

from __future__ import annotations

from rag_lab.agent.chat import ChatModel, ChatReply, OpenAICompatibleChat
from rag_lab.agent.loop import (
    Agent,
    AgentConfig,
    AgentResult,
    CitationCheck,
    EvidencePool,
    load_agent_prompt,
)
from rag_lab.agent.trace import AgentTrace, TraceStep

__all__ = [
    "Agent",
    "AgentConfig",
    "AgentResult",
    "AgentTrace",
    "ChatModel",
    "ChatReply",
    "CitationCheck",
    "EvidencePool",
    "OpenAICompatibleChat",
    "TraceStep",
    "load_agent_prompt",
]
