"""Make the GUI packages importable and keep every test independent of the real backend."""
import sys
from pathlib import Path

import pytest

GUI_DIR = Path(__file__).resolve().parent.parent
if str(GUI_DIR) not in sys.path:
    sys.path.insert(0, str(GUI_DIR))


@pytest.fixture(autouse=True)
def _reset_backend(monkeypatch):
    """Every test starts with no backend chosen and the default (placeholder) selection."""
    from integration import agent_interface

    monkeypatch.delenv("GUI_BACKEND", raising=False)
    agent_interface.set_backend(None)
    yield
    agent_interface.set_backend(None)
