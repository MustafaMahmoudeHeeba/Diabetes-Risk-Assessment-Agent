"""JSON Lines logging: one line per iteration (contract: Logging).

Logs never contain environment variables or API keys. Tool inputs can contain health
values the user typed, so use made-up values when testing.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_log_path() -> Path:
    """logs/agent_log.jsonl in the project root; override with AGENT_LOG_FILE or AGENT_LOG_DIR."""
    explicit = os.getenv("AGENT_LOG_FILE")
    if explicit:
        return Path(explicit)
    log_dir = Path(os.getenv("AGENT_LOG_DIR") or (PROJECT_ROOT / "logs"))
    return log_dir / "agent_log.jsonl"


def log_iteration(
    iteration: int,
    action: str,
    tool_input: Any,
    tool_output: Any,
    reason: Optional[str],
    thread_id: Optional[str] = None,
    request_id: Optional[str] = None,
) -> dict:
    """Append one JSON line and print a brief console line. Never raises."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id,
        "request_id": request_id,
        "iteration": iteration,
        "action": action,
        "tool_input": tool_input,
        "tool_output": tool_output,
        "reason": reason,
    }
    try:
        path = get_log_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except Exception:  # logging must never break the agent
        pass
    if os.getenv("AGENT_LOG_CONSOLE", "1") != "0":
        try:
            status = ""
            if isinstance(tool_output, dict) and "ok" in tool_output:
                status = " ok" if tool_output.get("ok") else " FAILED"
            print(f"  [iter {iteration}] {action}{status}", file=sys.stderr)
        except Exception:
            pass
    return record


def ids_from_config(config: Optional[dict]) -> tuple:
    """(thread_id, request_id) from a LangGraph run config."""
    configurable = (config or {}).get("configurable", {}) or {}
    return configurable.get("thread_id"), configurable.get("request_id")
