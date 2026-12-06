"""AI Assistant page: conversation on the left, execution monitor on the right."""
from __future__ import annotations

import streamlit as st

import session_state as S
from components.chat_interface import render_chat_input, render_chat_panel
from components.execution_monitor import render_execution_monitor
from components.message_components import render_disclaimer


def render() -> None:
    state = st.session_state
    head, toggle = st.columns([4, 1.4], vertical_alignment="center")
    with head:
        st.markdown(
            '<div class="page-head"><h1>AI Assistant</h1>'
            '<p class="page-sub">Ask a question. The agent decides which tools to use.</p></div>',
            unsafe_allow_html=True,
        )
    with toggle:
        st.toggle("Execution details", key="show_monitor")

    # Chat box first: it stays pinned to the bottom and is visible (disabled) while the agent works.
    render_chat_input(state)

    busy = bool(state.get("pending") or state.get("inflight"))
    if state["show_monitor"]:
        chat_col, monitor_col = st.columns([2.2, 1], gap="large")
        with monitor_col:  # drawn before the (blocking) chat column so it already shows "waiting"
            render_execution_monitor(state.get("last_response"), busy=bool(state.get("pending")))
    else:
        chat_col = st.container()
    with chat_col:
        render_chat_panel(state)
    render_disclaimer(compact=True)
