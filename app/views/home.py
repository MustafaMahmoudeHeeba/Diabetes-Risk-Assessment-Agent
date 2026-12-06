"""Home: welcome, call to action, three capabilities, how it works."""
from __future__ import annotations

import streamlit as st

import gui_config as cfg
import session_state as S
from components.icons import icon_uri, pulse_line_uri
from components.message_components import esc, render_disclaimer

FEATURES = (
    (
        "pulse",
        "ML Risk Assessment",
        "A trained machine-learning model can give an educational risk estimate. The assistant asks for the "
        "values it needs during the conversation.",
    ),
    (
        "document",
        "Medical Knowledge Retrieval",
        "Searches a collection of diabetes health documents and brings back the relevant passages with their "
        "sources.",
    ),
    (
        "graph",
        "Knowledge Graph Insights",
        "Looks up how conditions, symptoms, risk factors and screening tests are connected in a knowledge graph.",
    ),
)

STEPS = (
    ("Ask a question", "Write it in your own words, in English or Arabic."),
    ("The agent analyzes the request", "It works out what you are asking and what is still missing."),
    ("It selects relevant tools", "Documents, the knowledge graph or the risk model, only when they help."),
    ("You get a response", "The answer is written from what the tools returned."),
)


def _open_chat() -> None:
    S.navigate(st.session_state, "chat")


def render() -> None:
    st.markdown(
        f'<section class="hero"><div class="hero-copy"><h1>Understand diabetes risk, with answers you can trace</h1>'
        f"<p>Ask about risk factors, symptoms, prevention or screening. The assistant explains what medical documents "
        f"and a knowledge graph say, and can estimate risk from the values you give it.</p></div>"
        f'<img class="hero-line" src="{pulse_line_uri()}" alt=""></section>',
        unsafe_allow_html=True,
    )
    cta, _ = st.columns([1.2, 2.8])
    with cta:
        st.button("Start assessment / Ask AI", key="home_cta", type="primary", icon=":material/chat:", width="stretch", on_click=_open_chat)

    st.markdown('<h2 class="section-title">What it can do</h2>', unsafe_allow_html=True)
    columns = st.columns(3, gap="medium")
    for column, (icon, title, text) in zip(columns, FEATURES):
        with column:
            st.markdown(
                f'<div class="card feature"><img src="{icon_uri(icon, "#0B7F83", 26)}" alt="" width="26" height="26">'
                f"<h3>{esc(title)}</h3><p>{esc(text)}</p></div>",
                unsafe_allow_html=True,
            )

    st.markdown('<h2 class="section-title">How it works</h2>', unsafe_allow_html=True)
    items = "".join(
        f'<li><span class="step-no">{i}</span><div><strong>{esc(title)}</strong><p>{esc(text)}</p></div></li>'
        for i, (title, text) in enumerate(STEPS, start=1)
    )
    st.markdown(f'<ol class="steps">{items}</ol>', unsafe_allow_html=True)
    render_disclaimer()
