"""LangGraph agent entry point."""
from typing import Any, Dict, Optional


def run_agent(user_input: str, session_state: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run the agent for one user turn."""
    raise NotImplementedError("run_agent is not implemented")
