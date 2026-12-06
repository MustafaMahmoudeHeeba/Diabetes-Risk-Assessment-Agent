"""Chat: empty state with suggestions, message history, agent call with loading state, input box."""
from __future__ import annotations

from typing import Any

import streamlit as st

import gui_config as cfg
import session_state as S
from components.message_components import render_chat_message, render_loading, render_notice
from integration import agent_interface as agent


# ----------------------------------------------------------------------- callbacks
def _use_suggestion(text: str) -> None:
    S.submit_user_text(st.session_state, text)


def _retry() -> None:
    S.retry_interrupted(st.session_state)


def _dismiss() -> None:
    S.dismiss_interrupted(st.session_state)


# ----------------------------------------------------------------------- pieces
def render_empty_state() -> None:
    st.markdown(
        '<div class="empty"><div class="empty-title">Ask a question about diabetes</div>'
        '<div class="empty-text">Pick an example or write your own. The answer comes from the connected agent only; '
        "nothing is shown until it responds.</div></div>",
        unsafe_allow_html=True,
    )
    left, right = st.columns(2)
    for index, question in enumerate(cfg.SUGGESTED_QUESTIONS):
        with (left if index % 2 == 0 else right):
            st.button(
                question,
                key=f"suggest_{index}",
                icon=":material/arrow_outward:",
                width="stretch",
                on_click=_use_suggestion,
                args=(question,),
            )
    st.markdown(f'<div class="privacy-note">{cfg.PRIVACY_NOTE}</div>', unsafe_allow_html=True)


def _render_interrupted(state: Any) -> None:
    render_notice("warning", "The last request was interrupted", "No answer was recorded for your last message.")
    left, right, _ = st.columns([1, 1, 3])
    left.button("Send again", key="retry_btn", icon=":material/replay:", on_click=_retry)
    right.button("Dismiss", key="dismiss_btn", on_click=_dismiss)


def _run_pending(state: Any) -> None:
    """Send the queued message to the agent. Nothing that can stop the script runs between call and record."""
    request = S.take_pending(state)
    if request is None:
        return
    slot = render_loading()
    response = agent.call_agent(request["text"], state["thread_id"], request["is_reply"])
    S.record_response(state, response)  # state is saved BEFORE any further Streamlit call
    slot.empty()
    st.rerun()


def render_chat_panel(state: Any) -> None:
    """History + processing. Must run inside the layout column that should contain the conversation."""
    if state.get("input_error"):
        render_notice("warning", "Message not sent", state["input_error"])
        state["input_error"] = None
    messages = state["messages"]
    if not messages and not state.get("pending"):
        render_empty_state()
    for message in messages:
        render_chat_message(message)
    if state.get("inflight") and not state.get("pending"):
        _render_interrupted(state)
        return
    if state.get("pending"):
        _run_pending(state)


def render_chat_input(state: Any) -> None:
    """Chat box (its arrow is the Send button). Must be called at the top level of the page."""
    busy = bool(state.get("pending") or state.get("inflight"))
    placeholder = (
        "Reply to the assistant's question…" if state.get("awaiting_reply") else "Ask about diabetes risk, symptoms, prevention…"
    )
    text = st.chat_input(placeholder, key="chat_box", max_chars=cfg.MAX_INPUT_CHARS, disabled=busy)
    if text is not None:
        S.submit_user_text(state, text)  # the result (or the validation error) is shown after the rerun
        st.rerun()
