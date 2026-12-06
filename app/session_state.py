"""Session helpers. Every function takes the state mapping as its first argument.

In the app that mapping is ``st.session_state``; in tests it is a plain ``dict``, so none of this logic
needs Streamlit or a backend to be tested.

Everything lives in memory for the current browser session only. Nothing is written to disk.
"""
from __future__ import annotations

import uuid
from typing import Any, Dict, List, MutableMapping, Optional, Tuple

import gui_config as cfg
from integration.agent_interface import AgentResponse, STATUS_ERROR, STATUS_UNAVAILABLE, validate_user_text

State = MutableMapping[str, Any]

# message roles
ROLE_USER = "user"
ROLE_ASSISTANT = "assistant"
ROLE_NOTICE = "notice"  # written by the GUI (not connected, error). Never shown as the assistant speaking.


def new_thread_id() -> str:
    """Unique id for one conversation (same format the project's CLI uses)."""
    return uuid.uuid4().hex


def _defaults() -> Dict[str, Any]:
    return {
        "page": cfg.DEFAULT_PAGE,
        "thread_id": new_thread_id(),
        "messages": [],  # [{"role", "content", "kind"?}]
        "awaiting_reply": False,  # True when the agent asked a question: the next message is_reply=True
        "last_response": None,  # AgentResponse.to_dict() of the newest call = "current execution"
        "pending": None,  # {"text", "is_reply"}: queued, not sent yet
        "inflight": None,  # same shape: sent, no result recorded yet (detects interrupted runs)
        "archive": [],  # earlier conversations of this session (in memory only)
        "service_status": None,  # list[dict] from an explicit "Check services" click, else None
        "show_monitor": True,
        "input_error": None,
    }


def init_state(state: State) -> None:
    """Create every key that does not exist yet. Safe to call on each rerun."""
    for key, value in _defaults().items():
        if key not in state:
            state[key] = value


# --------------------------------------------------------------------------- navigation
def navigate(state: State, page: str) -> None:
    if any(page == page_id for page_id, _label, _icon in cfg.PAGES):
        state["page"] = page


# --------------------------------------------------------------------------- messages
def add_message(state: State, role: str, content: str, **extra: Any) -> None:
    state["messages"].append({"role": role, "content": content, **extra})


def submit_user_text(state: State, raw_text: Any) -> Tuple[bool, str]:
    """Validate a message and queue it. Returns (accepted, error_text).

    The message is added to the visible history immediately; the agent call happens afterwards.
    ``is_reply`` is True only when the previous response asked the user a question.
    """
    check = validate_user_text(raw_text)
    if not check.ok:
        state["input_error"] = check.error
        return False, check.error
    if state.get("pending") or state.get("inflight"):
        message = "Please wait for the current answer before sending another message."
        state["input_error"] = message
        return False, message
    state["input_error"] = None
    add_message(state, ROLE_USER, check.text)
    state["pending"] = {"text": check.text, "is_reply": bool(state.get("awaiting_reply"))}
    state["awaiting_reply"] = False
    return True, ""


def take_pending(state: State) -> Optional[Dict[str, Any]]:
    """Move the queued request to 'in flight' and return it (None when nothing is queued)."""
    pending = state.get("pending")
    if not pending:
        return None
    state["pending"] = None
    state["inflight"] = pending
    return pending


def record_response(state: State, response: AgentResponse) -> None:
    """Store the result of an agent call and clear the in-flight marker.

    * a normal answer or a follow-up question becomes an assistant message
    * a GUI-side problem (not connected, error) becomes a notice, not an assistant message
    * ``awaiting_reply`` is set from the backend status so the next message is sent as a reply
    """
    data = response.to_dict()
    state["last_response"] = data
    state["inflight"] = None
    if response.status == STATUS_UNAVAILABLE:
        add_message(state, ROLE_NOTICE, response.message, kind="info", title="Backend not connected")
        state["awaiting_reply"] = False
    elif response.status == STATUS_ERROR or not response.has_message:
        text = response.message if response.has_message else "The agent returned an empty response. Please try again."
        add_message(state, ROLE_NOTICE, text, kind="error", title="The request did not complete")
        state["awaiting_reply"] = False
    else:
        add_message(state, ROLE_ASSISTANT, response.message, status=response.status)
        state["awaiting_reply"] = response.is_waiting


def retry_interrupted(state: State) -> bool:
    """Re-queue a request whose result was never recorded (the page was interrupted mid-call)."""
    stale = state.get("inflight")
    if not stale:
        return False
    state["inflight"] = None
    state["pending"] = dict(stale)
    return True


def dismiss_interrupted(state: State) -> None:
    state["inflight"] = None


# --------------------------------------------------------------------------- conversations
def _conversation_title(messages: List[Dict[str, Any]]) -> str:
    for message in messages:
        if message.get("role") == ROLE_USER:
            text = " ".join(str(message.get("content", "")).split())
            return text if len(text) <= 46 else text[:45] + "…"
    return "Conversation"


def _snapshot(state: State) -> Dict[str, Any]:
    return {
        "thread_id": state["thread_id"],
        "title": _conversation_title(state["messages"]),
        "messages": list(state["messages"]),
        "awaiting_reply": bool(state.get("awaiting_reply")),
        "last_response": state.get("last_response"),
    }


def _archive_current(state: State) -> None:
    """Keep the current conversation in the in-memory history when it has any messages."""
    if not state["messages"]:
        return
    kept = [c for c in state["archive"] if c["thread_id"] != state["thread_id"]]
    kept.insert(0, _snapshot(state))
    state["archive"] = kept[: cfg.MAX_ARCHIVED_CONVERSATIONS]


def _reset_current(state: State, thread_id: str) -> None:
    state["thread_id"] = thread_id
    state["messages"] = []
    state["awaiting_reply"] = False
    state["last_response"] = None
    state["pending"] = None
    state["inflight"] = None
    state["input_error"] = None


def start_new_conversation(state: State) -> str:
    """New thread id, empty chat, empty execution monitor. Old backend threads are NOT touched or deleted."""
    _archive_current(state)
    thread_id = new_thread_id()
    _reset_current(state, thread_id)
    return thread_id


def open_archived_conversation(state: State, thread_id: str) -> bool:
    """Show an earlier conversation again and continue it with its own thread id.

    The backend may no longer remember it (for example after a server restart); the GUI cannot know.
    """
    target = next((c for c in state["archive"] if c["thread_id"] == thread_id), None)
    if target is None:
        return False
    _archive_current(state)
    state["archive"] = [c for c in state["archive"] if c["thread_id"] != thread_id]
    _reset_current(state, target["thread_id"])
    state["messages"] = list(target["messages"])
    state["awaiting_reply"] = bool(target["awaiting_reply"])
    state["last_response"] = target["last_response"]
    return True


def clear_history(state: State) -> None:
    """Forget the in-memory list of earlier conversations (does not touch the backend)."""
    state["archive"] = []
