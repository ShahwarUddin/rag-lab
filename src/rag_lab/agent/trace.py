"""Trace records: every step the agent takes, with its inputs, outputs and cost."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

StepKind = Literal["decompose", "retrieve", "decide", "answer", "verify", "repair"]
StopReason = Literal["sufficient", "max_rounds", "no_new_evidence", "repeated_query", "no_query"]


class TraceStep(BaseModel):
    """One step of the agent: a model call, a retrieval or a repair of the answer."""

    kind: StepKind
    round: int = Field(ge=0, description="Retrieve-read round of the step; 0 outside the loop")
    data: dict[str, Any] = Field(default_factory=dict, description="JSON-serialisable details")
    latency_s: float = Field(default=0.0, ge=0.0)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = Field(default=None, description="Why a model reply was not usable")


class AgentTrace(BaseModel):
    """The ordered steps of one agent run and why the loop stopped."""

    question: str
    steps: list[TraceStep] = Field(default_factory=list)
    stop_reason: StopReason | None = None

    def add(self, step: TraceStep) -> TraceStep:
        """Append ``step`` and return it."""
        self.steps.append(step)
        return step

    @property
    def llm_calls(self) -> int:
        """Number of model calls (every step except retrieval and repair)."""
        return sum(1 for s in self.steps if s.kind not in {"retrieve", "repair"})

    @property
    def searches(self) -> int:
        """Number of retriever calls."""
        return sum(1 for s in self.steps if s.kind == "retrieve")

    @property
    def prompt_tokens(self) -> int:
        """Prompt tokens over all model calls."""
        return sum(s.prompt_tokens for s in self.steps)

    @property
    def completion_tokens(self) -> int:
        """Completion tokens over all model calls."""
        return sum(s.completion_tokens for s in self.steps)

    @property
    def latency_s(self) -> float:
        """Summed step latencies (model calls and retrieval, without retry back-off)."""
        return sum(s.latency_s for s in self.steps)

    def write_jsonl(self, path: Path) -> None:
        """Append the trace to ``path`` as one JSON line."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.model_dump(mode="json"), ensure_ascii=False) + "\n")
