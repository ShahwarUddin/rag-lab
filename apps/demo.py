"""Streamlit demo: ask a question against one experiment config and inspect every step.

Run from the repository root (the generators in the configs point at local vLLM
servers; start them first, see the config headers)::

    uv sync --all-groups
    uv run streamlit run apps/demo.py

All logic lives in :mod:`rag_lab.demo`; this file only draws it.
"""

from __future__ import annotations

import os
from pathlib import Path

import openai
import streamlit as st

from rag_lab.agent import AgentConfig
from rag_lab.demo import DemoResult, DemoSession, list_configs, trace_rows
from rag_lab.env import MissingAPIKeyError

# RAG_LAB_DEMO_CONFIGS points the app at another folder of experiment configs.
CONFIG_DIR = Path(
    os.environ.get("RAG_LAB_DEMO_CONFIGS") or Path(__file__).resolve().parent.parent / "configs"
)


@st.cache_resource(show_spinner="Loading and chunking the dataset...")
def get_session(path: str) -> DemoSession:
    """One session per config file, shared across reruns."""
    return DemoSession.from_yaml(Path(path))


def sidebar() -> tuple[DemoSession, str, str, AgentConfig | None, bool]:
    """Config, retriever, generator and mode pickers."""
    st.sidebar.header("Pipeline")
    configs = list_configs(CONFIG_DIR)
    if not configs:
        st.error(f"No experiment configs found under {CONFIG_DIR}.")
        st.stop()
    path = st.sidebar.selectbox("Config", configs, format_func=lambda p: p.stem)
    session = get_session(str(path))
    cfg = session.config
    st.sidebar.caption(
        f"Dataset `{cfg.dataset.name}` ({cfg.dataset.split}), {len(session.chunks)} chunks, "
        f"top {cfg.top_k} passages per answer."
    )
    retriever = st.sidebar.selectbox("Retriever", session.retriever_names)
    generator = st.sidebar.selectbox("Generator", session.generator_names)

    mode = st.sidebar.radio("Mode", ["plain", "agent"], horizontal=True)
    verify = st.sidebar.checkbox("Check citations", value=True)
    agent = None
    if mode == "agent":
        agent = AgentConfig(
            decompose=st.sidebar.checkbox("Decompose the question", value=True),
            max_queries=st.sidebar.slider("Sub-queries", 1, 5, 3),
            max_rounds=st.sidebar.slider("Retrieve-read rounds", 1, 5, 3),
            k=cfg.top_k,
            max_contexts=cfg.top_k,
            verify=verify,
            on_unsupported="drop",
        )
    return session, retriever, generator, agent, verify


def show_result(result: DemoResult) -> None:
    """Answer with citation verdicts, then the passages, then the trace."""
    answer = result.answer
    st.subheader("Answer")
    st.markdown(answer.text)
    cols = st.columns(4)
    cols[0].metric("Abstained", "yes" if answer.abstained else "no")
    cols[1].metric("Citations", len(answer.cited_ids))
    cols[2].metric("LLM calls", result.trace.llm_calls)
    cols[3].metric("Latency", f"{result.trace.latency_s:.1f} s")
    if answer.invalid_citations:
        st.warning(f"Citations to missing passages: {answer.invalid_citations}")
    if result.draft is not None and result.draft.text != answer.text:
        rejected = sum(1 for c in result.checks if c.supported is False)
        st.info(f"{rejected} rejected citation(s) removed from the answer.")
        with st.expander("Answer before the citation check"):
            st.markdown(result.draft.text)
    if result.checks:
        st.markdown("**Citation checks**")
        verdicts = {True: "supported", False: "rejected", None: "no verdict"}
        st.dataframe(
            [
                {"sentence": c.statement, "passage": c.passage, "verdict": verdicts[c.supported]}
                for c in result.checks
            ],
            hide_index=True,
        )

    st.subheader("Passages in context")
    relevant = result.relevant_in_context
    if relevant is not None:
        st.caption(f"{relevant} of {len(result.passages)} passages are from a relevant document.")
    for p in result.passages:
        tags = []
        if p.cited:
            tags.append("cited" if p.supported is not False else "cited, rejected")
        elif p.supported is False:
            tags.append("citation rejected and removed")
        if p.relevance:
            tags.append(f"relevant ({p.relevance})")
        label = f"[{p.number}] {p.title or p.chunk.doc_id}" + (
            f" | {', '.join(tags)}" if tags else ""
        )
        with st.expander(label, expanded=p.cited):
            st.write(p.chunk.text)
            st.caption(f"chunk `{p.chunk.id}` of document `{p.chunk.doc_id}`")

    st.subheader("Trace")
    stop = result.trace.stop_reason
    st.caption(
        f"{result.trace.searches} searches, {result.trace.llm_calls} LLM calls, "
        f"{result.trace.prompt_tokens + result.trace.completion_tokens} tokens; "
        f"loop stopped: {stop}."
    )
    st.dataframe(trace_rows(result.trace), hide_index=True)
    with st.expander("Raw trace (JSON)"):
        st.json(result.trace.model_dump(mode="json"))
    st.caption(f"Question sent to the generator: {result.question}")


def main() -> None:
    """Draw the page."""
    st.set_page_config(page_title="rag-lab demo", layout="wide")
    st.title("rag-lab demo")
    session, retriever, generator, agent, verify = sidebar()

    examples = ["(type your own)"] + [q.text for q in session.queries[:50]]
    example = st.selectbox("Example query from the dataset", examples)
    default = "" if example == examples[0] else example
    query = st.text_area("Question", value=default, height=80)
    if not st.button("Ask", type="primary") or not query.strip():
        return
    try:
        with st.spinner("Retrieving and answering..."):
            result = session.ask(query, retriever, generator, agent=agent, verify=verify)
    except (MissingAPIKeyError, openai.APIError) as exc:
        st.error(f"The model call failed: {exc}")
        return
    show_result(result)


main()
