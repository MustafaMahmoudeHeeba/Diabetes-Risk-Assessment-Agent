"""Execution monitor: shows ONLY metadata that the backend actually returned.

* A field the backend did not send is shown as "Not available from backend".
* Nothing is guessed from the question, nothing is generated, no reasoning or prompts are shown.
* The only value measured by the GUI itself is the response time, and it is labelled as such.
"""
from __future__ import annotations

from typing import Any, List, Mapping, Optional

import streamlit as st

import gui_config as cfg
from components.message_components import esc, not_available_html, status_badge_html


def tool_label(name: str) -> str:
    return cfg.TOOL_LABELS.get(name, name)


def _metric(label: str, value_html: str, hint: str = "") -> str:
    hint_html = f'<div class="metric-hint">{esc(hint)}</div>' if hint else ""
    return f'<div class="metric"><div class="metric-label">{esc(label)}</div><div class="metric-value">{value_html}</div>{hint_html}</div>'


def _iterations_html(iterations: Optional[int]) -> str:
    if iterations is None:
        return not_available_html()
    return f"{esc(iterations)}<span class='of'> / {cfg.MAX_ITERATIONS}</span>"


def _limit_html(limit_reached: Optional[bool]) -> str:
    if limit_reached is None:
        return not_available_html()
    return '<span class="badge badge-bad">Yes</span>' if limit_reached else '<span class="badge badge-ok">No</span>'


def _time_html(seconds: Optional[float]) -> str:
    return not_available_html() if seconds is None else f"{seconds:.1f}<span class='of'> s</span>"


def _iteration_bar(iterations: Optional[int]) -> str:
    if iterations is None:
        return ""
    used = max(0, min(iterations, cfg.MAX_ITERATIONS))
    cells = "".join(f'<i class="{"on" if i < used else ""}"></i>' for i in range(cfg.MAX_ITERATIONS))
    return f'<div class="iter-bar" aria-label="{used} of {cfg.MAX_ITERATIONS} iterations used">{cells}</div>'


def _tools_used_html(tools_used: Optional[List[str]]) -> str:
    if tools_used is None:
        return not_available_html()
    if not tools_used:
        return '<span class="muted">No tools were called in this request.</span>'
    return "".join(f'<span class="chip">{esc(tool_label(name))}</span>' for name in tools_used)


def _event_state(event: Mapping[str, Any]) -> str:
    ok = event.get("ok")
    return "ok" if ok is True else "bad" if ok is False else "muted"


def _event_state_text(event: Mapping[str, Any]) -> str:
    ok = event.get("ok")
    return "completed" if ok is True else "failed" if ok is False else "result not reported"


def _render_tool_history(history: Optional[List[Mapping[str, Any]]]) -> None:
    st.markdown('<div class="mon-heading">Tool execution history</div>', unsafe_allow_html=True)
    if history is None:
        st.markdown(not_available_html(), unsafe_allow_html=True)
        return
    if not history:
        st.markdown('<span class="muted">The backend reported no tool executions for this request.</span>', unsafe_allow_html=True)
        return
    for index, event in enumerate(history, start=1):
        name = str(event.get("name", "tool"))
        icon = ":material/check_circle:" if event.get("ok") is True else ":material/error:" if event.get("ok") is False else ":material/help:"
        with st.expander(f"{index}. {tool_label(name)}", icon=icon):
            rows = [
                ("Tool", f"<code>{esc(name)}</code>"),
                ("State", f'<span class="badge badge-{_event_state(event)}">{esc(_event_state_text(event))}</span>'),
                ("Input summary", esc(event["input_summary"]) if event.get("input_summary") else not_available_html()),
                ("Output summary", esc(event["output_summary"]) if event.get("output_summary") else not_available_html()),
            ]
            if event.get("error"):
                rows.append(("Error", esc(event["error"])))
            sources = event.get("sources") or []
            if sources:
                rows.append(("Sources", "<br>".join(esc(s) for s in sources)))
            st.markdown(
                '<dl class="kv">' + "".join(f"<dt>{esc(k)}</dt><dd>{v}</dd>" for k, v in rows) + "</dl>",
                unsafe_allow_html=True,
            )


def _timeline_items(response: Mapping[str, Any]) -> List[tuple]:
    """(tone, text) events built ONLY from backend data. No timestamps are shown because none are provided."""
    items: List[tuple] = [("ok", "Request received by the agent")]
    history = response.get("tool_history")
    if history:
        for event in history:
            tone = _event_state(event)
            items.append((tone, f"{tool_label(str(event.get('name', 'tool')))} — {_event_state_text(event)}"))
    status = response.get("status")
    if status == "waiting_for_user":
        items.append(("wait", "Agent asked a follow-up question"))
    elif status == "finished":
        items.append(("ok", "Final response returned"))
    elif status in ("error", "unavailable"):
        items.append(("bad", "Request ended with an error" if status == "error" else "No backend connected"))
    return items


def _render_timeline(response: Mapping[str, Any]) -> None:
    st.markdown('<div class="mon-heading">Execution timeline</div>', unsafe_allow_html=True)
    if response.get("status") == "unavailable":
        st.markdown('<span class="muted">No execution took place because no backend is connected.</span>', unsafe_allow_html=True)
        return
    items = _timeline_items(response)
    rows = "".join(f'<li class="tl-{tone}"><span>{esc(text)}</span></li>' for tone, text in items)
    note = ""
    if response.get("tool_history") is None:
        note = f'<div class="tl-note">Tool steps: {not_available_html()}</div>'
    st.markdown(f'<ol class="timeline">{rows}</ol>{note}', unsafe_allow_html=True)


def render_execution_monitor(response: Optional[Mapping[str, Any]], busy: bool = False) -> None:
    """Draw the monitor for the newest agent call. ``response`` is ``AgentResponse.to_dict()`` or None."""
    with st.container(border=True, key="monitor_panel"):
        st.markdown('<div class="mon-title">Agent execution</div>', unsafe_allow_html=True)
        if busy:
            st.markdown('<span class="muted">Waiting for the agent to respond…</span>', unsafe_allow_html=True)
            return
        if not response:
            st.markdown(
                '<span class="muted">No request yet. After the agent answers, its status, iterations and tool activity '
                "appear here.</span>",
                unsafe_allow_html=True,
            )
            st.markdown('<div class="mon-foot">Only observable execution metadata is shown. Internal reasoning and prompts are never displayed.</div>', unsafe_allow_html=True)
            return

        st.markdown(
            f'<div class="mon-status"><span>Agent status</span>{status_badge_html(response.get("status"))}</div>',
            unsafe_allow_html=True,
        )
        iterations = response.get("iterations")
        st.markdown(
            '<div class="metric-grid">'
            + _metric("Iterations", _iterations_html(iterations), f"Maximum {cfg.MAX_ITERATIONS}")
            + _metric("Limit reached", _limit_html(response.get("limit_reached")))
            + _metric("Response time", _time_html(response.get("elapsed_seconds")), "measured by this GUI")
            + "</div>"
            + _iteration_bar(iterations),
            unsafe_allow_html=True,
        )
        if response.get("limit_reached") is True:
            st.markdown(
                f'<div class="notice notice-warning"><div class="notice-body">All {cfg.MAX_ITERATIONS} steps were used. '
                "Some parts of the question may be unresolved.</div></div>",
                unsafe_allow_html=True,
            )

        st.markdown('<div class="mon-heading">Tools used</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="chips">{_tools_used_html(response.get("tools_used"))}</div>', unsafe_allow_html=True)

        _render_tool_history(response.get("tool_history"))
        _render_timeline(response)
        st.markdown(
            '<div class="mon-foot">Only observable execution metadata is shown. Internal reasoning and prompts are never displayed.</div>',
            unsafe_allow_html=True,
        )
