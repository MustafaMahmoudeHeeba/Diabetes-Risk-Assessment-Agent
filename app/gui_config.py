"""Central configuration for the Diabetes Risk Assessment GUI.

NOTE: this file is called ``gui_config.py`` (not ``config.py``) on purpose.
The original project already has a ``config/`` package (``config/settings.py``).
If this GUI shipped a top-level ``config.py`` next to ``streamlit_app.py``, Python
would import *it* instead of the backend package and ``from config import settings``
would break inside the agent, the RAG module and the Neo4j module.

Nothing in this file is a secret and nothing here talks to the backend.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

# --------------------------------------------------------------------------- paths
APP_DIR = Path(__file__).resolve().parent
CSS_PATH = APP_DIR / "styles" / "custom.css"
ASSETS_DIR = APP_DIR / "assets"

# --------------------------------------------------------------------------- branding
APP_NAME = "Diabetes Risk Assessment Assistant"
APP_SHORT_NAME = "Diabetes Risk Assistant"
PAGE_ICON = ":material/glucose:"  # shown in the browser tab (Material Symbols name)

# --------------------------------------------------------------------------- agent limits (display only)
# The backend is the single source of truth for the iteration limit (agent/state.py: MAX_ITERATIONS = 5).
# The GUI only uses this number to draw "3 / 5". It never enforces the limit.
MAX_ITERATIONS = 5

# --------------------------------------------------------------------------- input limits
MAX_INPUT_CHARS = 2000  # longest user message accepted by the GUI
MAX_SUMMARY_CHARS = 300  # longest tool input/output summary shown in the monitor
MAX_ARCHIVED_CONVERSATIONS = 10  # in-memory only, lost when the browser session ends

# --------------------------------------------------------------------------- integration
BACKEND_ENV_VAR = "GUI_BACKEND"  # "placeholder" (default) or "langgraph"
BACKEND_PLACEHOLDER = "placeholder"
BACKEND_LANGGRAPH = "langgraph"

# --------------------------------------------------------------------------- texts
NOT_AVAILABLE = "Not available from backend"

DISCLAIMER = (
    "This application is an educational and informational tool. It does not provide medical diagnosis "
    "or replace professional medical advice. Always consult a qualified healthcare professional for "
    "medical decisions."
)
DISCLAIMER_SHORT = "Educational tool only. Not a diagnosis. Talk to a healthcare professional about your health."

PRIVACY_NOTE = (
    "Avoid typing names or other identifying details. Messages are sent to the agent backend, "
    "which may record them in its own logs."
)

SUGGESTED_QUESTIONS: Tuple[str, ...] = (
    "What are the common risk factors for diabetes?",
    "Explain the relationship between obesity and diabetes.",
    "What lifestyle changes can help reduce diabetes risk?",
    "What does the medical knowledge base say about Type 2 diabetes?",
)

# --------------------------------------------------------------------------- navigation
# (page id, sidebar label, Material icon)
PAGES: Tuple[Tuple[str, str, str], ...] = (
    ("home", "Home", ":material/home:"),
    ("chat", "AI Assistant", ":material/chat:"),
    ("risk", "Risk Assessment", ":material/monitoring:"),
    ("about", "About Project", ":material/info:"),
)
DEFAULT_PAGE = "home"

# --------------------------------------------------------------------------- display labels
# Cosmetic only: unknown tool names are always shown exactly as the backend reports them.
TOOL_LABELS: Dict[str, str] = {
    "search_health_documents": "Medical documents (RAG)",
    "query_diabetes_graph": "Knowledge graph",
    "predict_diabetes_risk": "ML risk model",
}

STATUS_LABELS: Dict[str, str] = {
    "finished": "Finished",
    "waiting_for_user": "Waiting for your reply",
    "error": "Error",
    "unavailable": "Backend not connected",
    "unknown": "Unknown",
}

# Streamlit "tone" used for each status badge in custom.css: ok | wait | bad | muted
STATUS_TONES: Dict[str, str] = {
    "finished": "ok",
    "waiting_for_user": "wait",
    "error": "bad",
    "unavailable": "muted",
    "unknown": "muted",
}


def selected_backend_name() -> str:
    """Backend selected through the GUI_BACKEND environment variable (default: placeholder)."""
    value = (os.getenv(BACKEND_ENV_VAR) or BACKEND_PLACEHOLDER).strip().lower()
    return value or BACKEND_PLACEHOLDER
