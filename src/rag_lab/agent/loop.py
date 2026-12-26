"""The agentic RAG loop: decompose, retrieve and read until the evidence suffices, answer, verify.

One run of :class:`Agent` does the following, logging every step in an :class:`AgentTrace`:

1. **decompose** (optional): a chat model turns the question into at most
   ``max_queries`` standalone search queries; the question itself is always searched.
2. **retrieve**: each pending query is searched; hits join an evidence pool ranked
   by reciprocal rank fusion over all searches so far, so a passage several
   queries find rises to the top.
3. **decide**: the model reads the top ``max_contexts`` passages and says whether
   they suffice, or names one follow-up query. The loop stops when the evidence
   suffices, after ``max_rounds`` rounds, when a search adds no new passage, or
   when the model repeats a query or gives none.
4. **answer**: the generator answers from the top ``max_contexts`` passages.
5. **verify** (optional): the model checks, for every cited sentence, whether each
   passage it cites supports it.
6. **repair** (optional, ``on_unsupported``): act on citations the verifier rejected,
   either by dropping those citation markers from the answer (``"drop"``) or by
   answering again without the passages that supported none of their citations,
   checking the new answer and dropping whatever still fails (``"reanswer"``).

With ``decompose=False`` and ``max_rounds=1`` the agent makes no planning call and
answers from the plain top-``max_contexts`` retrieval, i.e. it reduces to the
plain pipeline plus the optional citation check.
"""

from __future__ import annotations

import re
import string
import time
from collections.abc import Mapping, Sequence
from functools import cache
from importlib import resources
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from rag_lab.agent.chat import ChatModel, ChatReply
from rag_lab.agent.trace import AgentTrace, StepKind, StopReason, TraceStep
from rag_lab.eval.answers import parse_json_object
from rag_lab.generate.base import Answer, Generator
from rag_lab.generate.prompt import (
    CITATION_RE,
    format_context,
    parse_citations,
    remove_citations,
)
from rag_lab.index.base import Retriever
from rag_lab.models import Chunk, RetrievedChunk

AGENT_SYSTEM = "You plan and check searches for a question-answering system. Reply with JSON only."
_PUNCT = str.maketrans("", "", string.punctuation)
_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
_LEADING_CITATIONS_RE = re.compile(rf"\s*(?:{CITATION_RE.pattern}\s*)+[.;,]?")


@cache
def load_agent_prompt(name: str, version: str = "v1") -> str:
    """Return the agent prompt template ``<name>_<version>.txt`` (``$``-placeholders)."""
    if name not in {"decompose", "decide", "verify"} or not re.fullmatch(r"v\d+", version):
        raise ValueError(f"unknown agent prompt {name!r} {version!r}")
    path = resources.files("rag_lab.agent").joinpath("prompts", f"{name}_{version}.txt")
    if not path.is_file():
        raise ValueError(f"unknown agent prompt version {version!r} for {name!r}")
    return path.read_text(encoding="utf-8").strip()


def _render(template: str, **values: str) -> str:
    return string.Template(template).safe_substitute(values)


RepairMode = Literal["report", "drop", "reanswer"]


class AgentConfig(BaseModel):
    """Knobs of the agent loop."""

    model_config = ConfigDict(extra="forbid")

    decompose: bool = True
    max_queries: int = Field(default=3, ge=1, description="Sub-queries from decomposition")
    max_rounds: int = Field(default=3, ge=1, description="Retrieve-read rounds")
    k: int = Field(default=5, ge=1, description="Hits per search")
    max_contexts: int = Field(default=5, ge=1, description="Passages shown to decide and answer")
    rrf_k: int = Field(default=10, ge=1, description="Reciprocal rank fusion constant")
    first_search_weight: float = Field(
        default=1.0,
        ge=1.0,
        description="RRF weight of the first search (the question or raw query) in the pool",
    )
    verify: bool = True
    prompt_version: str = "v1"
    max_context_chars: int | None = Field(default=2000, ge=1)
    on_unsupported: RepairMode = Field(
        default="report",
        description="What to do with rejected citations: report them, drop them, or re-answer",
    )


class CitationCheck(BaseModel):
    """Whether one cited passage supports one sentence of the answer."""

    statement: str
    passage: int = Field(ge=1, description="1-based passage number in the answer's context")
    chunk_id: str
    supported: bool | None = Field(description="None when the verifier gave no verdict")


class AgentResult(BaseModel):
    """The final answer, the citation checks and the full trace of one agent run."""

    answer: Answer
    trace: AgentTrace
    citation_checks: list[CitationCheck] = Field(
        default_factory=list, description="Verdicts of the last citation check"
    )
    draft: Answer | None = Field(
        default=None, description="The first answer, when a repair changed it"
    )
    dropped: list[CitationCheck] = Field(
        default_factory=list, description="Rejected citations removed from the final answer"
    )

    @property
    def supported_citation_rate(self) -> float | None:
        """Share of checked citations the verifier found supported (``None`` if none)."""
        verdicts = [c.supported for c in self.citation_checks if c.supported is not None]
        return sum(verdicts) / len(verdicts) if verdicts else None


class EvidencePool:
    """Passages from every search so far, ranked by reciprocal rank fusion."""

    def __init__(self, rrf_k: int = 10) -> None:
        """Create an empty pool; ``rrf_k`` damps the weight of top ranks."""
        self.rrf_k = rrf_k
        self._chunks: dict[str, Chunk] = {}
        self._scores: dict[str, float] = {}

    def __len__(self) -> int:
        """Number of distinct passages."""
        return len(self._chunks)

    def add(self, hits: Sequence[RetrievedChunk], weight: float = 1.0) -> list[str]:
        """Fuse one search's ``hits`` with RRF ``weight``; return the ids that were new."""
        if weight <= 0:
            raise ValueError("weight must be > 0")
        new = []
        for hit in hits:
            cid = hit.chunk.id
            if cid not in self._chunks:
                self._chunks[cid] = hit.chunk
                self._scores[cid] = 0.0
                new.append(cid)
            self._scores[cid] += weight / (self.rrf_k + hit.rank)
        return new

    def top(self, n: int) -> list[Chunk]:
        """The ``n`` best passages; ties keep the order in which passages were first found."""
        order = {cid: i for i, cid in enumerate(self._chunks)}
        ids = sorted(self._chunks, key=lambda cid: (-self._scores[cid], order[cid]))
        return [self._chunks[cid] for cid in ids[:n]]


def normalize_query(query: str) -> str:
    """Lowercase, drop punctuation and collapse whitespace, to spot repeated queries."""
    return " ".join(query.lower().translate(_PUNCT).split())


def parse_queries(text: str, max_queries: int) -> list[str]:
    """The ``queries`` list of a decomposition reply, cleaned, de-duplicated and capped."""
    reply = parse_json_object(text)
    raw = reply.get("queries")
    if not isinstance(raw, list):
        raise ValueError("decomposition reply has no 'queries' list")
    queries: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            continue
        key = normalize_query(item)
        if key and key not in seen:
            seen.add(key)
            queries.append(" ".join(item.split()))
    return queries[:max_queries]


def parse_decision(text: str) -> tuple[bool, str, str]:
    """``(sufficient, missing, query)`` from a decide reply; raises ``ValueError`` if malformed."""
    reply = parse_json_object(text)
    sufficient = reply.get("sufficient")
    if isinstance(sufficient, str) and sufficient.lower() in {"true", "false"}:
        sufficient = sufficient.lower() == "true"
    if not isinstance(sufficient, bool):
        raise ValueError("decide reply has no boolean 'sufficient'")
    missing = reply.get("missing") or ""
    query = reply.get("query") or ""
    if not isinstance(missing, str) or not isinstance(query, str):
        raise ValueError("decide reply 'missing' and 'query' must be strings")
    return sufficient, missing.strip(), " ".join(query.split())


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """``(start, end)`` offsets of the sentences of ``text``, whitespace trimmed.

    Citation markers placed after a sentence's full stop (``"Claim. [2] Next."``)
    belong to that sentence.
    """
    bounds = [0] + [i for m in _SENTENCE_END_RE.finditer(text) for i in m.span()] + [len(text)]
    spans: list[tuple[int, int]] = []
    for start, end in zip(bounds[::2], bounds[1::2], strict=True):
        lead = _LEADING_CITATIONS_RE.match(text, start, end)
        if spans and lead:
            spans[-1] = (spans[-1][0], start + len(lead.group(0).rstrip()))
            start = lead.end()
        part = text[start:end]
        if part.strip(" .;,"):
            start += len(part) - len(part.lstrip())
            end -= len(part) - len(part.rstrip())
            spans.append((start, end))
    return spans


def _cited_spans(text: str, n_contexts: int) -> list[tuple[int, int, list[int]]]:
    spans = []
    for start, end in _sentence_spans(text):
        valid, _ = parse_citations(text[start:end], n_contexts)
        if valid:
            spans.append((start, end, valid))
    return spans


def split_statements(text: str, n_contexts: int) -> list[tuple[str, list[int]]]:
    """Sentences of ``text`` that cite valid passages, each with its passage numbers.

    Citation markers placed after a sentence's full stop (``"Claim. [2] Next."``)
    belong to that sentence. Sentences without a valid citation are left out.
    """
    return [(text[s:e], valid) for s, e, valid in _cited_spans(text, n_contexts)]


def drop_citations(text: str, n_contexts: int, rejected: Mapping[int, set[int]]) -> str:
    """Remove the citations ``rejected`` maps to from ``text``; the sentences stay.

    ``rejected`` maps a 1-based statement number of :func:`split_statements` to the
    passage numbers whose citations to remove in that sentence only. A marker that
    loses all its numbers disappears together with the space before it.
    """
    marker = re.compile(rf"(\s*){CITATION_RE.pattern}")

    def edit(sentence: str, bad: set[int]) -> str:
        out: list[str] = []
        pos, carry = 0, ""
        for m in marker.finditer(sentence):
            if m.start() > pos:
                out.append(sentence[pos : m.start()])
                carry = ""
            space = m.group(1)
            kept = [n.strip() for n in m.group(2).split(",") if int(n) not in bad]
            if kept:
                # a removed marker right before passes on its space: "it [1][2]" -> "it [2]"
                body = m.group(0)[len(space) :]
                out.append(f"{space or carry}{body[0]}{', '.join(kept)}{body[-1]}")
                carry = ""
            else:
                carry = carry or space
            pos = m.end()
        out.append(sentence[pos:])
        return "".join(out)

    spans = _cited_spans(text, n_contexts)
    for i in sorted(rejected, reverse=True):
        if 1 <= i <= len(spans) and rejected[i]:
            start, end, _ = spans[i - 1]
            text = text[:start] + edit(text[start:end], rejected[i]) + text[end:]
    return text


def parse_checks(text: str) -> dict[tuple[int, int], bool]:
    """``(statement, passage) -> supported`` from a verify reply; malformed entries are skipped."""
    reply = parse_json_object(text)
    raw = reply.get("checks")
    if not isinstance(raw, list):
        raise ValueError("verify reply has no 'checks' list")
    checks: dict[tuple[int, int], bool] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        s, p, ok = item.get("statement"), item.get("passage"), item.get("supported")
        if isinstance(s, int) and isinstance(p, int) and isinstance(ok, bool):
            checks[(s, p)] = ok
    return checks


def _unsupported_passages(checks: Sequence[CitationCheck]) -> list[str]:
    """Ids of cited passages the verifier rejected every time and never accepted."""
    accepted = {c.chunk_id for c in checks if c.supported is True}
    rejected = [c.chunk_id for c in checks if c.supported is False]
    return [cid for cid in dict.fromkeys(rejected) if cid not in accepted]


def _without_citations(
    answer: Answer, contexts: Sequence[Chunk], checks: Sequence[CitationCheck]
) -> Answer:
    """``answer`` with every citation its ``checks`` rejected removed.

    ``checks`` must come from verifying ``answer``: one per statement and cited passage,
    in order, as :meth:`Agent._verify` lists them.
    """
    statements = split_statements(answer.text, len(contexts))
    pairs = [(i, p) for i, (_, ps) in enumerate(statements, start=1) for p in ps]
    if [p for _, p in pairs] != [c.passage for c in checks]:
        raise ValueError("checks do not belong to this answer")
    rejected: dict[int, set[int]] = {}
    for (i, p), check in zip(pairs, checks, strict=True):
        if check.supported is False:
            rejected.setdefault(i, set()).add(p)
    text = drop_citations(answer.text, len(contexts), rejected)
    valid, invalid = parse_citations(text, len(contexts))
    return answer.model_copy(
        update={
            "text": text,
            "cited_ids": [contexts[p - 1].id for p in valid],
            "invalid_citations": invalid,
        }
    )


def _step_from_reply(kind: StepKind, round_: int, reply: ChatReply, **data: Any) -> TraceStep:
    return TraceStep(
        kind=kind,
        round=round_,
        data={"reply": reply.text, **data},
        latency_s=reply.latency_s,
        prompt_tokens=reply.prompt_tokens,
        completion_tokens=reply.completion_tokens,
    )


class Agent:
    """Agentic RAG over a retriever, a generator and a chat model for planning and checks."""

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        chat: ChatModel,
        config: AgentConfig | None = None,
    ) -> None:
        """Create the agent; prompts are loaded now so an unknown version fails early."""
        self.retriever = retriever
        self.generator = generator
        self.chat = chat
        self.config = config or AgentConfig()
        version = self.config.prompt_version
        self._prompts = {
            n: load_agent_prompt(n, version) for n in ("decompose", "decide", "verify")
        }

    def _ask(self, prompt: str) -> ChatReply:
        return self.chat.complete(
            [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": prompt}]
        )

    def _passages(self, chunks: Sequence[Chunk]) -> str:
        return format_context(chunks, self.config.max_context_chars) or "(no passages)"

    def run(self, question: str, query: str | None = None) -> AgentResult:
        """Answer ``question`` and return the answer, citation checks and trace.

        ``query`` is the first search instead of the question, for datasets whose
        question wraps the raw query in a template (a SciFact claim asked as
        "supported or refuted?"), so the agent searches what the plain pipeline searches.
        """
        cfg = self.config
        trace = AgentTrace(question=question)
        pending = [" ".join((query or question).split())]
        if cfg.decompose:
            pending += self._decompose(question, trace, pending[0])

        pool = EvidencePool(cfg.rrf_k)
        searched: list[str] = []
        stop: StopReason = "max_rounds"
        for round_ in range(1, cfg.max_rounds + 1):
            new_ids = []
            for query in pending:
                weight = cfg.first_search_weight if not searched else 1.0
                new_ids += self._search(query, round_, pool, trace, weight)
                searched.append(query)
            if not new_ids:
                stop = "no_new_evidence"
                break
            if round_ == cfg.max_rounds:
                break
            decision = self._decide(question, searched, pool, round_, trace)
            if decision is None:
                stop = "no_query"
                break
            if decision == "":
                stop = "sufficient"
                break
            if normalize_query(decision) in {normalize_query(q) for q in searched}:
                stop = "repeated_query"
                break
            pending = [decision]
        trace.stop_reason = stop

        contexts = pool.top(cfg.max_contexts)
        answer = self.generator.generate(question, contexts)
        trace.add(
            TraceStep(
                kind="answer",
                round=0,
                data={"text": answer.text, "context_ids": answer.context_ids},
                latency_s=answer.latency_s,
                prompt_tokens=answer.prompt_tokens or 0,
                completion_tokens=answer.completion_tokens or 0,
            )
        )
        checks = self._verify(answer, contexts, trace) if cfg.verify else []
        if cfg.on_unsupported == "report" or not any(c.supported is False for c in checks):
            return AgentResult(answer=answer, trace=trace, citation_checks=checks)
        return self._repair(question, answer, contexts, checks, pool, trace)

    def _repair(
        self,
        question: str,
        answer: Answer,
        contexts: Sequence[Chunk],
        checks: list[CitationCheck],
        pool: EvidencePool,
        trace: AgentTrace,
    ) -> AgentResult:
        """Drop rejected citations, or re-answer without passages that support nothing."""
        draft, removed = answer, []
        if self.config.on_unsupported == "reanswer":
            removed = _unsupported_passages(checks)
        if removed:
            # Free slots are filled from the pool, so the generator sees as many passages.
            pool_top = pool.top(self.config.max_contexts + len(removed))
            contexts = [c for c in pool_top if c.id not in removed][: self.config.max_contexts]
            answer = self.generator.generate(question, contexts)
            trace.add(
                TraceStep(
                    kind="answer",
                    round=0,
                    data={"text": answer.text, "context_ids": answer.context_ids, "repair": True},
                    latency_s=answer.latency_s,
                    prompt_tokens=answer.prompt_tokens or 0,
                    completion_tokens=answer.completion_tokens or 0,
                )
            )
            checks = self._verify(answer, contexts, trace)
        dropped = [c for c in checks if c.supported is False]
        if dropped:
            answer = _without_citations(answer, contexts, checks)
        trace.add(
            TraceStep(
                kind="repair",
                round=0,
                data={
                    "mode": self.config.on_unsupported,
                    "removed_ids": removed,
                    "dropped": [[c.statement, c.passage] for c in dropped],
                    "text": answer.text,
                },
            )
        )
        return AgentResult(
            answer=answer, trace=trace, citation_checks=checks, draft=draft, dropped=dropped
        )

    def _decompose(self, question: str, trace: AgentTrace, first: str) -> list[str]:
        prompt = _render(
            self._prompts["decompose"], question=question, max_queries=str(self.config.max_queries)
        )
        reply = self._ask(prompt)
        step = trace.add(_step_from_reply("decompose", 0, reply))
        try:
            queries = parse_queries(reply.text, self.config.max_queries)
        except ValueError as exc:
            step.error = str(exc)
            return []
        own = {normalize_query(question), normalize_query(first)}
        queries = [q for q in queries if normalize_query(q) not in own]
        step.data["queries"] = queries
        return queries

    def _search(
        self, query: str, round_: int, pool: EvidencePool, trace: AgentTrace, weight: float = 1.0
    ) -> list[str]:
        start = time.perf_counter()
        hits = self.retriever.search(query, k=self.config.k)
        latency = time.perf_counter() - start
        new = pool.add(hits, weight)
        trace.add(
            TraceStep(
                kind="retrieve",
                round=round_,
                data={
                    "query": query,
                    "hit_ids": [h.chunk.id for h in hits],
                    "new_ids": new,
                    "weight": weight,
                },
                latency_s=latency,
            )
        )
        return new

    def _decide(
        self,
        question: str,
        searched: Sequence[str],
        pool: EvidencePool,
        round_: int,
        trace: AgentTrace,
    ) -> str | None:
        """``""`` when the evidence suffices, a follow-up query, or ``None`` if there is none."""
        shown = pool.top(self.config.max_contexts)
        prompt = _render(
            self._prompts["decide"],
            question=question,
            searched="\n".join(f"- {q}" for q in searched),
            passages=self._passages(shown),
        )
        reply = self._ask(prompt)
        step = trace.add(_step_from_reply("decide", round_, reply, shown_ids=[c.id for c in shown]))
        try:
            sufficient, missing, query = parse_decision(reply.text)
        except ValueError as exc:
            step.error = str(exc)
            return None
        step.data.update(sufficient=sufficient, missing=missing, query=query)
        if sufficient:
            return ""
        return query or None

    def _verify(
        self, answer: Answer, contexts: Sequence[Chunk], trace: AgentTrace
    ) -> list[CitationCheck]:
        statements = split_statements(answer.text, len(contexts))
        if answer.abstained or not statements:
            return []
        cited = sorted({p for _, ps in statements for p in ps})
        # Only the cited passages are shown, under their numbers in the answer.
        passages = "\n\n".join(
            f"[{p}] " + format_context([contexts[p - 1]], self.config.max_context_chars)[4:]
            for p in cited
        )
        listed = "\n".join(
            f"S{i} (cites {', '.join(map(str, ps))}): {remove_citations(s).strip()}"
            for i, (s, ps) in enumerate(statements, start=1)
        )
        prompt = _render(self._prompts["verify"], passages=passages, statements=listed)
        reply = self._ask(prompt)
        step = trace.add(_step_from_reply("verify", 0, reply))
        try:
            verdicts = parse_checks(reply.text)
        except ValueError as exc:
            step.error = str(exc)
            verdicts = {}
        checks = [
            CitationCheck(
                statement=sentence,
                passage=p,
                chunk_id=contexts[p - 1].id,
                supported=verdicts.get((i, p)),
            )
            for i, (sentence, ps) in enumerate(statements, start=1)
            for p in ps
        ]
        step.data["checks"] = [c.model_dump() for c in checks]
        return checks
