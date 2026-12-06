"""Sidebar: branding, navigation, new conversation, disclaimer and application status."""
from __future__ import annotations

from dataclasses import asdict

import streamlit as st

import gui_config as cfg
import session_state as S
from components.icons import logo_mark_uri
from components.message_components import esc
from integration import agent_interface as agent

_STATE_LABEL = {agent.SERVICE_READY: "Ready", agent.SERVICE_UNAVAILABLE: "Unavailable", agent.SERVICE_UNKNOWN: "Not verified"}
_STATE_TONE = {agent.SERVICE_READY: "ok", agent.SERVICE_UNAVAILABLE: "bad", agent.SERVICE_UNKNOWN: "muted"}


# ----------------------------------------------------------------------- callbacks (run before the rerun)
def _go(page: str) -> None:
    S.navigate(st.session_state, page)


def _new_conversation() -> None:
    S.start_new_conversation(st.session_state)
    S.navigate(st.session_state, "chat")


def _open_archived(thread_id: str) -> None:
    if S.open_archived_conversation(st.session_state, thread_id):
        S.navigate(st.session_state, "chat")


def _clear_history() -> None:
    S.clear_history(st.session_state)


def _check_services() -> None:
    result = agent.get_service_status()
    st.session_state["service_status"] = None if result is None else [asdict(item) for item in result]


# ----------------------------------------------------------------------- sections
def _brand() -> None:
    st.markdown(
        f'<div class="brand"><img src="{logo_mark_uri(38)}" alt="" width="38" height="38">'
        f'<div class="brand-text"><div class="brand-name">{esc(cfg.APP_NAME)}</div>'
        f'<div class="brand-sub">Educational AI assistant</div></div></div>',
        unsafe_allow_html=True,
    )


def _navigation() -> None:
    current = st.session_state["page"]
    for page_id, label, icon in cfg.PAGES:
        st.button(
            label,
            key=f"nav_{page_id}",
            icon=icon,
            type="primary" if page_id == current else "secondary",
            width="stretch",
            on_click=_go,
            args=(page_id,),
        )


def _history() -> None:
    archive = st.session_state["archive"]
    if not archive:
        return
    with st.expander("Earlier conversations", icon=":material/history:"):
        st.caption("Kept in this browser session only. The agent may no longer remember older ones.")
        for item in archive:
            st.button(
                item["title"],
                key=f"hist_{item['thread_id']}",
                width="stretch",
                on_click=_open_archived,
                args=(item["thread_id"],),
            )
        st.button("Clear list", key="hist_clear", icon=":material/delete:", on_click=_clear_history, width="stretch")


def _status() -> None:
    backend = agent.get_backend()
    caps = backend.capabilities
    st.markdown('<div class="side-heading">Application status</div>', unsafe_allow_html=True)
    tone, label = ("ok", "Adapter loaded") if caps.connected else ("muted", "Not connected")
    st.markdown(
        f'<div class="status-row"><span>Agent backend</span><span class="badge badge-{tone}">{label}</span></div>'
        f'<div class="status-detail">{esc(backend.name)}</div>',
        unsafe_allow_html=True,
    )
    reason = getattr(backend, "reason", "")
    if reason:
        st.markdown(f'<div class="status-detail">{esc(reason)}</div>', unsafe_allow_html=True)

    services = st.session_state.get("service_status")
    if services:
        for item in services:
            tone = _STATE_TONE.get(item["state"], "muted")
            st.markdown(
                f'<div class="status-row"><span>{esc(item["name"])}</span>'
                f'<span class="badge badge-{tone}">{esc(_STATE_LABEL.get(item["state"], "Not verified"))}</span></div>'
                + (f'<div class="status-detail">{esc(item["detail"])}</div>' if item.get("detail") else ""),
                unsafe_allow_html=True,
            )
    elif caps.service_status:
        st.markdown('<div class="status-detail">Services have not been checked yet.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-detail">Service status is not provided by the current integration.</div>', unsafe_allow_html=True)
    if caps.service_status:
        st.button("Check services", key="check_services", icon=":material/refresh:", on_click=_check_services, width="stretch")


def render_sidebar() -> None:
    with st.sidebar:
        _brand()
        _navigation()
        st.button("New conversation", key="new_conv", icon=":material/add:", on_click=_new_conversation, width="stretch")
        _history()
        st.markdown(f'<div class="side-disclaimer">{esc(cfg.DISCLAIMER_SHORT)}</div>', unsafe_allow_html=True)
        _status()
