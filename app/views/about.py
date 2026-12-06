"""About page: what the project is, how it is built, what the GUI does and does not do."""
from __future__ import annotations

import streamlit as st

import gui_config as cfg
from components.message_components import esc, render_disclaimer
from integration import agent_interface as agent

PARTS = (
    ("Agent", "A LangGraph workflow. On each step the model picks one action: call a tool, ask you a question, or finish. "
              f"A request uses at most {cfg.MAX_ITERATIONS} steps."),
    ("Machine learning tool", "A classifier trained on diabetes data that returns an educational risk category."),
    ("RAG tool", "Semantic search over diabetes health documents stored in ChromaDB."),
    ("Knowledge graph tool", "Relationship queries about conditions, symptoms, risk factors and tests in Neo4j."),
    ("This GUI", "Streamlit. It sends your message to the agent and shows what comes back. It does not contain any "
                 "medical logic."),
)


def render() -> None:
    st.markdown(
        '<div class="page-head"><h1>About this project</h1>'
        '<p class="page-sub">A university project: an agentic AI assistant for diabetes education.</p></div>',
        unsafe_allow_html=True,
    )
    rows = "".join(f"<dt>{esc(k)}</dt><dd>{esc(v)}</dd>" for k, v in PARTS)
    st.markdown(f'<div class="card"><h3>How it is built</h3><dl class="kv kv-wide">{rows}</dl></div>', unsafe_allow_html=True)

    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(
            '<div class="card"><h3>What the assistant is not</h3>'
            "<p>It does not diagnose diabetes, recommend treatment or medicine, or replace a doctor. "
            "It explains information and shows where it came from.</p></div>",
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            '<div class="card"><h3>Your data</h3>'
            "<p>This GUI keeps the conversation in memory for your browser session and writes nothing to disk. "
            "The connected agent has its own logging and may send messages to its language-model provider; check its "
            "documentation. Avoid personal details.</p></div>",
            unsafe_allow_html=True,
        )

    backend = agent.get_backend()
    st.markdown(
        f'<div class="card"><h3>Integration</h3><dl class="kv kv-wide">'
        f"<dt>Active backend</dt><dd>{esc(backend.name)}</dd>"
        f"<dt>Tool metadata</dt><dd>{'Provided by the adapter' if backend.capabilities.tool_metadata else esc(cfg.NOT_AVAILABLE)}</dd>"
        f"<dt>Service status</dt><dd>{'Provided by the adapter (on demand)' if backend.capabilities.service_status else esc(cfg.NOT_AVAILABLE)}</dd>"
        f"</dl></div>",
        unsafe_allow_html=True,
    )
    render_disclaimer()
