from __future__ import annotations

import json
from typing import Annotated, Any, Dict, List, Optional, Tuple, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.graph.message import add_messages

# The ONLY place the iteration limit is defined.
MAX_ITERATIONS = 5
# The longest run is about 11 graph steps; 15 leaves headroom.
RECURSION_LIMIT = 15

# Marker placed on the final AIMessage so a new request can find where the previous one ended.
FINAL_KIND = "final"

# How much of the earlier conversation is shown to the LLM (continuity without bloat).
MAX_HISTORY_TURNS = 4
MAX_HISTORY_ANSWER_CHARS = 700


class AgentState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]  # conversation history (never reset)
    tool_results: List[dict]  # result envelopes for the current request
    iteration_count: int  # LLM decisions used
    next_action: Optional[str]  # call_tool | ask_user | finish | None
    finish_reason: Optional[str]  # reason code given with `finish` (see tools.FinishReason)
    question: Optional[str]  # question for the user
    status: str  # running | waiting_for_user | finished
    final_answer: Optional[str]
    error: Optional[str]  # LLM failure text
    ml_inputs: Dict[str, Any]  # ML values collected so far in this request (see ml_inputs.py)


def new_turn(user_text: str, is_reply: bool) -> dict:
    """State update for a new request (full reset) or a reply to ask_user (partial reset)."""
    update: dict = {
        "messages": [HumanMessage(content=user_text)],
        "next_action": None,
        "question": None,
        "status": "running",
    }
    if not is_reply:
        update.update(
            {
                "tool_results": [],
                "iteration_count": 0,
                "final_answer": None,
                "error": None,
                "finish_reason": None,
                "ml_inputs": {},
            }
        )
    return update


def limit_reached(state: AgentState) -> bool:
    """True when all iterations are used and the last decision was not a finish."""
    return state.get("iteration_count", 0) >= MAX_ITERATIONS and state.get("next_action") != "finish"


# --------------------------------------------------------------------------- message helpers
def message_text(message: Any) -> str:
    """Plain text of a message whose content may be a string or a list of parts."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return str(content or "")


def _is_final(message: BaseMessage) -> bool:
    return isinstance(message, AIMessage) and (message.additional_kwargs or {}).get("kind") == FINAL_KIND


def _last_final_index(messages: List[BaseMessage]) -> int:
    idx = -1
    for i, m in enumerate(messages):
        if _is_final(m):
            idx = i
    return idx


def current_request_messages(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Messages of the current request (everything after the previous final answer)."""
    return list(messages[_last_final_index(messages) + 1 :])


def current_request_user_texts(messages: List[BaseMessage]) -> List[str]:
    """User texts of the current request (everything after the previous final answer)."""
    return [message_text(m) for m in current_request_messages(messages) if isinstance(m, HumanMessage)]


def latest_user_text(messages: List[BaseMessage]) -> str:
    """Text of the newest human message ('' if none)."""
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return message_text(m)
    return ""


def is_first_turn(messages: List[BaseMessage]) -> bool:
    """True while no request of this conversation has produced a final answer yet."""
    return _last_final_index(messages) < 0


def strip_answer_boilerplate(text: str) -> str:
    """Remove the program-added sections (notes, sources, disclaimer) from a stored final answer."""
    cut = len(text)
    for marker in ("\n\nRetrieval notes:", "\n\nSources:", "\n\nRetrieved documents", "\n\nDisclaimer:"):
        pos = text.find(marker)
        if pos != -1:
            cut = min(cut, pos)
    return text[:cut].strip()


def previous_requests(messages: List[BaseMessage], limit: int = MAX_HISTORY_TURNS) -> List[Tuple[str, str]]:
    """Compact (user_text, answer_text) pairs of earlier requests, oldest first, newest ``limit`` kept."""
    pairs: List[Tuple[str, str]] = []
    pending_user: List[str] = []
    for m in messages:
        if isinstance(m, HumanMessage):
            pending_user.append(message_text(m))
        elif _is_final(m):
            body = (m.additional_kwargs or {}).get("body") or strip_answer_boilerplate(message_text(m))
            body = " ".join(str(body).split())
            if len(body) > MAX_HISTORY_ANSWER_CHARS:
                body = body[: MAX_HISTORY_ANSWER_CHARS - 3] + "..."
            pairs.append((" / ".join(t for t in pending_user if t), body))
            pending_user = []
    return pairs[-limit:] if limit else pairs


def request_tool_history(messages: List[BaseMessage]) -> List[Dict[str, Any]]:
    """Tool calls made so far in the current request: [{"name", "args", "id", "envelope"}]."""
    history: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for m in current_request_messages(messages):
        if isinstance(m, AIMessage) and m.tool_calls:
            call = m.tool_calls[0]
            entry = {"name": call.get("name", ""), "args": call.get("args") or {}, "id": call.get("id"), "envelope": None}
            history.append(entry)
            if entry["id"]:
                by_id[entry["id"]] = entry
        elif isinstance(m, ToolMessage):
            entry = by_id.get(m.tool_call_id)
            if entry is not None:
                try:
                    entry["envelope"] = json.loads(message_text(m))
                except Exception:
                    entry["envelope"] = None
    return history
