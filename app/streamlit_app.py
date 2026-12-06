"""Entry point.   streamlit run gui_output/streamlit_app.py   (or app/streamlit_app.py after copying)

The GUI never imports the agent directly. All backend access goes through integration/agent_interface.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:  # makes `components`, `views`, `integration` importable from any launch folder
    sys.path.insert(0, str(APP_DIR))

import streamlit as st  # noqa: E402

import gui_config as cfg  # noqa: E402
import session_state as S  # noqa: E402
from components.sidebar import render_sidebar  # noqa: E402
from views import about, chat, home, risk  # noqa: E402

st.set_page_config(
    page_title=cfg.APP_NAME,
    page_icon=cfg.PAGE_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

ROUTES = {"home": home.render, "chat": chat.render, "risk": risk.render, "about": about.render}


def _inject_css() -> None:
    try:
        css = cfg.CSS_PATH.read_text(encoding="utf-8")
    except OSError:
        return  # the app still works unstyled
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def main() -> None:
    S.init_state(st.session_state)
    if st.session_state["page"] not in ROUTES:
        st.session_state["page"] = cfg.DEFAULT_PAGE
    _inject_css()
    render_sidebar()
    ROUTES[st.session_state["page"]]()


main()
