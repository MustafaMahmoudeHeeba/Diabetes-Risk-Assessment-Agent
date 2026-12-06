"""The ONLY file the GUI uses to talk to the agent backend.

    GUI (components, views)  ->  call_agent()  ->  backend.run()  ->  agent.graph.run_agent()
                                      |
                                      '-> normalize_response()  ->  AgentResponse

Why this layer exists
---------------------
* The GUI never imports the agent. Swapping the backend never touches a UI file.
* The backend only guarantees ``status``, ``message``, ``iterations``, ``limit_reached``.
  Everything else (``tools_used``, ``tool_history``) is OPTIONAL. When the backend does not
  send it, the value stays ``None`` and the GUI shows "Not available from backend".
  Nothing in this file invents tool calls, risk values or execution events.

How to connect the real agent
-----------------------------
Read ``README.md`` section 8. Short version: set ``GUI_BACKEND=langgraph`` (see
``integration/langgraph_backend.py``) or call ``set_backend(MyBackend())`` with any object
that has the three members of :class:`AgentBackend`.
"""
from __future__ import annotations

import importlib
import re
import time
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, runtime_checkable

import gui_config as cfg

# --------------------------------------------------------------------------- statuses
STATUS_FINISHED = "finished"  # backend: the answer is complete
STATUS_WAITING = "waiting_for_user"  # backend: the agent asked a question; the next message is a reply
STATUS_ERROR = "error"  # backend (or GUI) reported a failure
STATUS_UNAVAILABLE = "unavailable"  # GUI only: no backend is connected
STATUS_UNKNOWN = "unknown"  # backend sent no (or an empty) status

SERVICE_READY = "ready"
SERVICE_UNAVAILABLE = "unavailable"
SERVICE_UNKNOWN = "unknown"


# --------------------------------------------------------------------------- data classes
@dataclass(frozen=True)
class ToolEvent:
    """One tool execution as reported by the backend. Every field except ``name`` may be None."""

    name: str
    ok: Optional[bool] = None
    input_summary: Optional[str] = None
    output_summary: Optional[str] = None
    error: Optional[str] = None
    sources: Tuple[str, ...] = ()


@dataclass(frozen=True)
class AgentResponse:
    """Normalized answer of one agent call (what every GUI component reads)."""

    status: str
    message: str
    iterations: Optional[int] = None
    limit_reached: Optional[bool] = None
    tools_used: Optional[List[str]] = None  # None = backend did not say; [] = backend says "none"
    tool_history: Optional[List[ToolEvent]] = None  # None = backend did not say; [] = backend says "none"
    from_backend: bool = True  # False when the GUI wrote the message itself (not connected, validation, crash)
    elapsed_seconds: Optional[float] = None  # measured by the GUI around the call

    # ---- convenience ---------------------------------------------------------------------------
    @property
    def is_waiting(self) -> bool:
        return self.status == STATUS_WAITING

    @property
    def is_error(self) -> bool:
        return self.status in (STATUS_ERROR, STATUS_UNAVAILABLE)

    @property
    def has_message(self) -> bool:
        return bool(self.message and self.message.strip())

    def to_dict(self) -> Dict[str, Any]:
        """Plain dict (safe to keep in ``st.session_state``)."""
        return asdict(self)


@dataclass(frozen=True)
class ServiceStatus:
    """Health of one backend service. Only shown when the backend adapter actually reports it."""

    name: str
    state: str  # SERVICE_READY | SERVICE_UNAVAILABLE | SERVICE_UNKNOWN
    detail: str = ""


@dataclass(frozen=True)
class BackendCapabilities:
    """What the connected backend adapter can really provide. The placeholder provides nothing."""

    connected: bool = False  # run() reaches a real agent
    tool_metadata: bool = False  # run() returns tools_used / tool_history
    service_status: bool = False  # get_service_status() is implemented
    ml_via_chat: bool = False  # the agent can run the ML risk model from the conversation


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    text: str = ""
    error: str = ""


class BackendNotConnectedError(RuntimeError):
    """Raised by the placeholder backend. The GUI turns it into a clear 'not connected' notice."""


# --------------------------------------------------------------------------- backend contract
@runtime_checkable
class AgentBackend(Protocol):
    """What a backend adapter must provide. Replace the placeholder with your own implementation."""

    name: str
    capabilities: BackendCapabilities

    def run(self, user_text: str, thread_id: str, is_reply: bool = False) -> Mapping[str, Any]:
        """Call the agent. Must return a mapping with at least status/message/iterations/limit_reached."""
        ...

    def get_service_status(self) -> Optional[Sequence[ServiceStatus]]:
        """Return real service health, or None when the backend cannot report it."""
        ...


class PlaceholderBackend:
    """Default backend. It is NOT an agent and never produces an answer.

    Connect the real agent here (or select ``GUI_BACKEND=langgraph``):

        # TODO(integration): the one line that matters
        #   from agent.graph import run_agent
        #   return run_agent(user_text, thread_id, is_reply)
    """

    name = "Not connected (placeholder adapter)"
    capabilities = BackendCapabilities()

    def __init__(self, reason: str = ""):
        self.reason = reason  # why a requested real backend could not be loaded (never a secret)

    def run(self, user_text: str, thread_id: str, is_reply: bool = False) -> Mapping[str, Any]:
        raise BackendNotConnectedError(self.reason or "No agent backend is connected to this GUI yet.")

    def get_service_status(self) -> Optional[Sequence[ServiceStatus]]:
        return None


# --------------------------------------------------------------------------- backend selection
_BACKEND: Optional[AgentBackend] = None


def set_backend(backend: Optional[AgentBackend]) -> None:
    """Install a backend explicitly (tests, or your own startup code). ``None`` resets the choice."""
    global _BACKEND
    _BACKEND = backend


def get_backend() -> AgentBackend:
    """Return the active backend, creating it on first use.

    ``GUI_BACKEND=langgraph`` loads ``integration.langgraph_backend``. If that fails (for example the
    GUI is not inside the project yet) the placeholder is used and ``reason`` explains why.
    """
    global _BACKEND
    if _BACKEND is not None:
        return _BACKEND
    if cfg.selected_backend_name() == cfg.BACKEND_LANGGRAPH:
        try:
            module = importlib.import_module("integration.langgraph_backend")
            _BACKEND = module.LangGraphBackend()
        except Exception as exc:  # ImportError, missing project root, broken backend import...
            _BACKEND = PlaceholderBackend(
                "GUI_BACKEND=langgraph was requested but the agent could not be loaded "
                f"({type(exc).__name__}). Run the GUI from the project root and check README section 8."
            )
    else:
        _BACKEND = PlaceholderBackend()
    return _BACKEND


# --------------------------------------------------------------------------- input validation
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def validate_user_text(text: Any, max_chars: int = cfg.MAX_INPUT_CHARS) -> ValidationResult:
    """Clean and check one user message before it is sent. Never raises."""
    if not isinstance(text, str):
        return ValidationResult(False, error="Please type a message before sending.")
    cleaned = _CONTROL_CHARS.sub("", text).strip()
    if not cleaned:
        return ValidationResult(False, error="Please type a message before sending.")
    if len(cleaned) > max_chars:
        return ValidationResult(
            False,
            error=f"That message is {len(cleaned):,} characters long. The limit is {max_chars:,}. Please shorten it.",
        )
    return ValidationResult(True, text=cleaned)


# --------------------------------------------------------------------------- normalization helpers
def _clip(value: Any, limit: int = cfg.MAX_SUMMARY_CHARS) -> Optional[str]:
    if value is None:
        return None
    text = " ".join(str(value).split())
    if not text:
        return None
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    number = int(value)
    return number if number >= 0 else None


def _as_ok(raw: Mapping[str, Any]) -> Optional[bool]:
    ok = raw.get("ok")
    if isinstance(ok, bool):
        return ok
    status = raw.get("status")
    if isinstance(status, str):
        low = status.strip().lower()
        if low in ("ok", "success", "succeeded", "completed", "finished"):
            return True
        if low in ("failed", "failure", "error"):
            return False
    return None


def _normalize_sources(value: Any) -> Tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        return ()
    out: List[str] = []
    for item in value[:10]:
        if isinstance(item, str):
            label = _clip(item, 120)
        elif isinstance(item, Mapping):
            title = _clip(item.get("title") or item.get("name") or item.get("source"), 120)
            locator = _clip(item.get("locator") or item.get("page"), 40)
            label = f"{title} ({locator})" if title and locator else title
        else:
            label = None
        if label:
            out.append(label)
    return tuple(out)


def normalize_tool_event(raw: Any) -> Optional[ToolEvent]:
    """Turn one backend tool record into a ToolEvent. Returns None when it has no usable tool name."""
    if isinstance(raw, str):
        name = raw.strip()
        return ToolEvent(name=name) if name else None
    if not isinstance(raw, Mapping):
        return None
    name = raw.get("name") or raw.get("tool")
    if not isinstance(name, str) or not name.strip():
        return None
    return ToolEvent(
        name=name.strip(),
        ok=_as_ok(raw),
        input_summary=_clip(raw.get("input_summary")),
        output_summary=_clip(raw.get("output_summary")),
        error=_clip(raw.get("error")),
        sources=_normalize_sources(raw.get("sources")),
    )


def _normalize_history(value: Any) -> Optional[List[ToolEvent]]:
    """None when the backend did not send a usable list; [] when it explicitly sent an empty one."""
    if not isinstance(value, (list, tuple)):
        return None
    return [event for event in (normalize_tool_event(item) for item in value) if event is not None]


def _normalize_tools_used(value: Any, history: Optional[List[ToolEvent]]) -> Optional[List[str]]:
    if isinstance(value, (list, tuple)):
        names: List[str] = []
        for item in value:
            if isinstance(item, str) and item.strip() and item.strip() not in names:
                names.append(item.strip())
        return names
    if history is not None:  # derived from real history, not guessed from the question
        names = []
        for event in history:
            if event.name not in names:
                names.append(event.name)
        return names
    return None


def error_response(message: str, status: str = STATUS_ERROR, from_backend: bool = False) -> AgentResponse:
    """A response written by the GUI itself (validation problem, crash, not connected)."""
    return AgentResponse(status=status, message=message, from_backend=from_backend)


def normalize_response(raw: Any) -> AgentResponse:
    """Convert whatever the backend returned into an :class:`AgentResponse`. Never raises.

    Rules: missing optional fields stay ``None`` (never defaulted to made-up values); a missing status becomes
    ``"unknown"``; a non-mapping result becomes an error response.
    """
    if not isinstance(raw, Mapping):
        return error_response("The backend returned an unexpected response format. Please try again.")
    raw_status = raw.get("status")
    status = raw_status.strip().lower() if isinstance(raw_status, str) and raw_status.strip() else STATUS_UNKNOWN
    message = raw.get("message")
    message = message if isinstance(message, str) else ("" if message is None else str(message))
    limit = raw.get("limit_reached")
    history = _normalize_history(raw.get("tool_history"))
    return AgentResponse(
        status=status,
        message=message,
        iterations=_as_int(raw.get("iterations")),
        limit_reached=limit if isinstance(limit, bool) else None,
        tools_used=_normalize_tools_used(raw.get("tools_used"), history),
        tool_history=history,
        from_backend=True,
    )


# --------------------------------------------------------------------------- the call
def call_agent(
    user_text: str,
    thread_id: str,
    is_reply: bool = False,
    backend: Optional[AgentBackend] = None,
) -> AgentResponse:
    """Validate, call the backend and return a normalized response. NEVER raises.

    ``thread_id`` must stay the same for the whole conversation so the backend keeps its context.
    ``is_reply`` must be True when the previous response had ``status == "waiting_for_user"``.
    Exception details are not shown or logged (they can contain user text); only the exception type is.
    """
    check = validate_user_text(user_text)
    if not check.ok:
        return error_response(check.error)
    if not isinstance(thread_id, str) or not thread_id.strip():
        return error_response("This conversation has no thread id. Start a new conversation and try again.")
    started = time.perf_counter()
    try:
        active = backend if backend is not None else get_backend()
        raw = active.run(check.text, thread_id, bool(is_reply))
    except BackendNotConnectedError as exc:
        return error_response(str(exc), status=STATUS_UNAVAILABLE)
    except Exception as exc:  # the backend is expected not to raise, but a GUI must survive it anyway
        return error_response(f"The agent call failed unexpectedly ({type(exc).__name__}). Please try again.")
    response = normalize_response(raw)
    return replace(response, elapsed_seconds=round(time.perf_counter() - started, 2))


def get_service_status(backend: Optional[AgentBackend] = None) -> Optional[List[ServiceStatus]]:
    """Real service health from the backend, or None when it cannot report any. Never raises."""
    try:
        active = backend if backend is not None else get_backend()
        result = active.get_service_status()
    except Exception:
        return [ServiceStatus("Service check", SERVICE_UNKNOWN, "The status check failed.")]
    if result is None:
        return None
    return [s for s in result if isinstance(s, ServiceStatus)]
