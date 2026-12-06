"""Small reusable UI pieces: notices, disclaimer, status badge, chat bubbles.

Rule for this file: any text that comes from the backend or the user is either rendered with
``st.markdown`` (which escapes HTML) or passed through ``esc()`` before it is placed inside HTML.
"""
from __future__ import annotations

import html
from typing import Any, Dict, Mapping, Optional

import streamlit as st

import gui_config as cfg

AVATARS = {"user": ":material/person:", "assistant": ":material/health_and_safety:"}


def esc(value: Any) -> str:
    """HTML-escape any value for safe use inside custom markup."""
    return html.escape("" if value is None else str(value), quote=True)


def not_available_html() -> str:
    return f'<span class="na">{esc(cfg.NOT_AVAILABLE)}</span>'


def status_badge_html(status: Optional[str]) -> str:
    if not status:
        return not_available_html()
    tone = cfg.STATUS_TONES.get(status, "muted")
    label = cfg.STATUS_LABELS.get(status, status.replace("_", " ").capitalize())
    return f'<span class="badge badge-{tone}">{esc(label)}</span>'


def render_notice(kind: str, title: str, body: str = "") -> None:
    """Colored inline message. kind: info | warning | error | success."""
    kind = kind if kind in ("info", "warning", "error", "success") else "info"
    body_html = f'<div class="notice-body">{esc(body)}</div>' if body else ""
    st.markdown(
        f'<div class="notice notice-{kind}" role="status"><div class="notice-title">{esc(title)}</div>{body_html}</div>',
        unsafe_allow_html=True,
    )


def render_disclaimer(compact: bool = False) -> None:
    text = cfg.DISCLAIMER_SHORT if compact else cfg.DISCLAIMER
    st.markdown(f'<div class="disclaimer{" disclaimer-compact" if compact else ""}">{esc(text)}</div>', unsafe_allow_html=True)


def render_loading(text: str = "The agent is working on your question…"):
    """Return a placeholder showing animated dots. Call ``.empty()`` on it when the result is ready."""
    slot = st.empty()
    slot.markdown(
        f'<div class="loading" role="status" aria-live="polite"><span class="dots"><i></i><i></i><i></i></span>'
        f"<span>{esc(text)}</span></div>",
        unsafe_allow_html=True,
    )
    return slot


def render_chat_message(message: Mapping[str, Any]) -> None:
    """One history entry. User and assistant text is shown with st.markdown (escaped, never raw HTML)."""
    role = message.get("role")
    content = str(message.get("content", ""))
    if role == "user":
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(content)
    elif role == "assistant":
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            st.markdown(content)
            if message.get("status") == "waiting_for_user":
                st.markdown('<div class="reply-hint">The assistant is waiting for your answer. Reply below.</div>', unsafe_allow_html=True)
    else:
        render_notice(str(message.get("kind", "info")), str(message.get("title", "Notice")), content)
