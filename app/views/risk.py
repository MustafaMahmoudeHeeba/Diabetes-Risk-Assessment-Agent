"""Risk Assessment page.

There is deliberately NO form here. The GUI does not know the model's input fields, ranges or output
format, and inventing them would be wrong. When a backend is connected, the risk model is reached through the
conversation: the agent itself asks for the values it needs.
"""
from __future__ import annotations

import streamlit as st

import session_state as S
from components.message_components import render_disclaimer, render_notice
from integration import agent_interface as agent

REQUEST_TEXT = "I would like an educational estimate of my diabetes risk."


def _start_estimate() -> None:
    S.navigate(st.session_state, "chat")
    S.submit_user_text(st.session_state, REQUEST_TEXT)


def render() -> None:
    st.markdown(
        '<div class="page-head"><h1>Risk Assessment</h1>'
        '<p class="page-sub">Educational risk estimate from a machine-learning model.</p></div>',
        unsafe_allow_html=True,
    )
    caps = agent.get_backend().capabilities
    if not caps.ml_via_chat:
        render_notice(
            "info",
            "Requires backend integration",
            "No risk-model interface is connected to this GUI yet. Connect the agent (README, section 8) and this page "
            "will let you request an estimate through the assistant. No input form or result is shown until then.",
        )
        render_disclaimer()
        return

    with st.container(border=True):
        st.markdown(
            "**How it works.** You ask for an estimate in the chat. If the agent needs more information, it asks you "
            "for it, one question at a time. The result appears in the conversation, and the Execution details panel "
            "shows whether the risk model was called."
        )
        st.markdown(
            "The risk model may be unavailable in your setup. Use *Check services* in the sidebar to see its status."
        )
        st.button("Request an estimate in the chat", key="risk_cta", type="primary", icon=":material/chat:", on_click=_start_estimate)
    render_notice(
        "warning",
        "Keep personal details out",
        "Type only the values the agent asks for. Do not include your name or other identifying information.",
    )
    render_disclaimer()
