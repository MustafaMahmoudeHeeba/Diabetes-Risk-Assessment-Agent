"""Adapter for the real LangGraph agent (``agent.graph.run_agent``).

This module is NOT loaded by default. It is only imported when you start the GUI with

    GUI_BACKEND=langgraph        (PowerShell:  $env:GUI_BACKEND = "langgraph")

and nothing at module level imports the agent, so the GUI still runs without the backend.
The agent is imported lazily inside ``LangGraphBackend.__init__``.

What it does
------------
1. Calls ``run_agent(user_text, thread_id, is_reply)`` exactly as ``agent/cli.py`` does.
2. OPTIONAL enrichment: after the call it READS (never writes) the conversation state that the
   agent already keeps in its in-memory checkpointer, and turns the tool calls of this request into
   ``tool_history``. This needs no change to the backend. If anything about that fails, the plain
   four fields are still returned and the monitor shows "Not available from backend".
3. ``get_service_status()`` runs the same checks as ``python -m agent.check_services`` (on demand only).

Privacy: tool *inputs* of the ML tool can contain health values the user typed, so the monitor only
receives the NAMES of those fields, never their values.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from integration.agent_interface import (
    SERVICE_READY,
    SERVICE_UNAVAILABLE,
    SERVICE_UNKNOWN,
    BackendCapabilities,
    ServiceStatus,
)

# Tool names defined by the backend (agent/tools.py, agent/ml_tool.py).
TOOL_RAG = "search_health_documents"
TOOL_GRAPH = "query_diabetes_graph"
TOOL_ML = "predict_diabetes_risk"

FINAL_KIND = "final"  # additional_kwargs["kind"] on the final AIMessage (agent/state.py)
PROJECT_ROOT_ENV = "DIABETES_PROJECT_ROOT"


# =========================================================================== project root
def find_project_root(start: Optional[Path] = None) -> Optional[Path]:
    """Folder that contains ``agent/graph.py``: DIABETES_PROJECT_ROOT, else walk up from this file."""
    candidates: List[Path] = []
    explicit = os.getenv(PROJECT_ROOT_ENV)
    if explicit:
        candidates.append(Path(explicit))
    here = (start or Path(__file__)).resolve()
    candidates.extend(here.parents)
    for folder in candidates:
        if (folder / "agent" / "graph.py").is_file():
            return folder
    return None


def ensure_project_root_on_path() -> Path:
    root = find_project_root()
    if root is None:
        raise ImportError(
            "Could not find the project root (a folder containing agent/graph.py). Copy the GUI folder inside the "
            f"project, or set {PROJECT_ROOT_ENV}."
        )
    if str(root) not in sys.path:
        sys.path.append(str(root))  # append: never shadow the GUI's own packages
    return root


# =========================================================================== pure helpers (no backend imports)
def _kwargs(message: Any) -> Mapping[str, Any]:
    value = getattr(message, "additional_kwargs", None)
    return value if isinstance(value, Mapping) else {}


def _is_final(message: Any) -> bool:
    return getattr(message, "type", None) == "ai" and _kwargs(message).get("kind") == FINAL_KIND


def current_request_messages(messages: Sequence[Any], finished: bool) -> List[Any]:
    """Messages that belong to the request that just ran.

    After a finished request the newest final answer closes it, so the request is what lies between the
    previous final answer and this one. While the agent waits for a reply there is no new final answer yet,
    so the request is everything after the last one.
    """
    finals = [i for i, m in enumerate(messages) if _is_final(m)]
    if finished and finals:
        start = finals[-2] + 1 if len(finals) > 1 else 0
        return list(messages[start : finals[-1]])
    start = finals[-1] + 1 if finals else 0
    return list(messages[start:])


def _parse_envelope(message: Any) -> Optional[Dict[str, Any]]:
    content = getattr(message, "content", None)
    if isinstance(content, str):
        try:
            parsed = json.loads(content)
        except (ValueError, TypeError):
            return None
        return parsed if isinstance(parsed, dict) else None
    return None


def extract_tool_calls(messages: Sequence[Any]) -> List[Dict[str, Any]]:
    """[{"id", "name", "args", "envelope"}] for every tool call, in order, paired with its ToolMessage result."""
    calls: List[Dict[str, Any]] = []
    by_id: Dict[str, Dict[str, Any]] = {}
    for message in messages:
        kind = getattr(message, "type", None)
        if kind == "ai":
            for call in getattr(message, "tool_calls", None) or []:
                entry = {
                    "id": call.get("id"),
                    "name": call.get("name") or "",
                    "args": call.get("args") if isinstance(call.get("args"), dict) else {},
                    "envelope": None,
                }
                calls.append(entry)
                if entry["id"]:
                    by_id[entry["id"]] = entry
        elif kind == "tool":
            entry = by_id.get(getattr(message, "tool_call_id", None))
            if entry is not None:
                entry["envelope"] = _parse_envelope(message)
    return calls


def summarize_input(name: str, args: Mapping[str, Any]) -> Optional[str]:
    """Short, privacy-safe description of what a tool was asked."""
    if not isinstance(args, Mapping) or not args:
        return None
    if name == TOOL_RAG:
        query, top_k = args.get("query"), args.get("top_k")
        return f'search "{query}"' + (f", top {top_k} passages" if top_k else "") if query else None
    if name == TOOL_GRAPH:
        parts = [f"condition: {args.get('condition')}", f"query: {args.get('query_type') or 'overview'}"]
        if args.get("related_to"):
            parts.append(f"related to: {args['related_to']}")
        return ", ".join(parts)
    if name == TOOL_ML:
        given = sorted(k for k, v in args.items() if v is not None)
        return ("values provided for: " + ", ".join(given) + " (values hidden)") if given else None
    return "arguments: " + ", ".join(sorted(str(k) for k in args))


def summarize_output(name: str, envelope: Optional[Mapping[str, Any]]) -> Optional[str]:
    """Short description of what a tool returned (never the full passages)."""
    if not isinstance(envelope, Mapping):
        return None
    if not envelope.get("ok"):
        return None  # the failure text goes in the separate ``error`` field
    data = envelope.get("data") if isinstance(envelope.get("data"), Mapping) else {}
    status = data.get("status")
    parts: List[str] = [f"status: {status}"] if status else []
    if name == TOOL_RAG:
        passages = data.get("passages")
        if isinstance(passages, list):
            parts.append(f"{len(passages)} passage(s)")
    elif name == TOOL_GRAPH:
        if isinstance(data.get("count"), int):
            parts.append(f"{data['count']} relationship(s)" + (f" for {data['entity']}" if data.get("entity") else ""))
    elif name == TOOL_ML:
        if status == "ok" and data.get("risk_category"):
            parts.append(f"risk category: {data['risk_category']}")
        missing = data.get("missing_inputs")
        if isinstance(missing, list) and missing:
            parts.append(f"{len(missing)} value(s) still needed")
    return "; ".join(parts) or "completed"


def _error_text(envelope: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not isinstance(envelope, Mapping) or envelope.get("ok"):
        return None
    error = envelope.get("error")
    if isinstance(error, Mapping):
        code, message = error.get("code"), error.get("message")
        return f"{code}: {message}" if code and message else (str(message or code) if (message or code) else None)
    return "The tool reported a failure."


def _envelope_sources(envelope: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(envelope, Mapping) or not isinstance(envelope.get("sources"), list):
        return []
    return [s for s in envelope["sources"] if isinstance(s, Mapping)]


def build_tool_history(messages: Sequence[Any], finished: bool) -> List[Dict[str, Any]]:
    """tool_history entries (dicts understood by ``normalize_tool_event``) for the request that just ran."""
    history: List[Dict[str, Any]] = []
    for call in extract_tool_calls(current_request_messages(messages, finished)):
        name, envelope = call["name"], call["envelope"]
        if not name:
            continue
        history.append(
            {
                "name": name,
                "ok": envelope.get("ok") if isinstance(envelope, Mapping) and isinstance(envelope.get("ok"), bool) else None,
                "input_summary": summarize_input(name, call["args"]),
                "output_summary": summarize_output(name, envelope),
                "error": _error_text(envelope),
                "sources": _envelope_sources(envelope),
            }
        )
    return history


# =========================================================================== the backend
class LangGraphBackend:
    """Adapter between the GUI contract (agent_interface.AgentBackend) and ``agent.graph.run_agent``."""

    name = "LangGraph agent (agent.graph.run_agent)"
    capabilities = BackendCapabilities(connected=True, tool_metadata=True, service_status=True, ml_via_chat=True)

    def __init__(self) -> None:
        ensure_project_root_on_path()
        from agent.graph import get_graph, run_agent  # lazy: only runs when this backend is selected

        self._run_agent = run_agent
        self._get_graph = get_graph

    # ------------------------------------------------------------------ run
    def run(self, user_text: str, thread_id: str, is_reply: bool = False) -> Mapping[str, Any]:
        result = dict(self._run_agent(user_text, thread_id, is_reply))  # the four guaranteed fields
        try:
            result.update(self._execution_metadata(thread_id, result.get("status")))
        except Exception:
            pass  # optional enrichment only: the monitor will say "Not available from backend"
        return result

    def _execution_metadata(self, thread_id: str, status: Optional[str]) -> Dict[str, Any]:
        snapshot = self._get_graph().get_state({"configurable": {"thread_id": thread_id}})
        values = getattr(snapshot, "values", None) or {}
        messages = list(values.get("messages") or [])
        history = build_tool_history(messages, finished=(status == "finished"))
        names: List[str] = []
        for event in history:
            if event["name"] not in names:
                names.append(event["name"])
        return {"tool_history": history, "tools_used": names}

    # ------------------------------------------------------------------ service status (on demand)
    def get_service_status(self) -> Sequence[ServiceStatus]:
        return [self._check_llm_key(), self._check_neo4j(), self._check_chroma(), self._check_ml()]

    @staticmethod
    def _check_llm_key() -> ServiceStatus:
        has_key = bool((os.getenv("GOOGLE_API_KEY") or "").strip())
        if has_key:
            return ServiceStatus("Language model", SERVICE_UNKNOWN, "API key is set (not tested with a live call)")
        return ServiceStatus("Language model", SERVICE_UNAVAILABLE, "GOOGLE_API_KEY is not set")

    @staticmethod
    def _check_neo4j() -> ServiceStatus:
        try:
            from config import settings
            from neo4j import GraphDatabase

            driver = GraphDatabase.driver(
                settings.NEO4J_URI, auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD), connection_timeout=3
            )
            try:
                driver.verify_connectivity()
            finally:
                driver.close()
            return ServiceStatus("Knowledge graph (Neo4j)", SERVICE_READY, "Connection verified")
        except Exception as exc:
            return ServiceStatus("Knowledge graph (Neo4j)", SERVICE_UNAVAILABLE, type(exc).__name__)

    @staticmethod
    def _check_chroma() -> ServiceStatus:
        try:
            import chromadb
            from config import settings

            client = chromadb.PersistentClient(path=str(settings.CHROMA_DIR))
            names = [c if isinstance(c, str) else c.name for c in client.list_collections()]
            if not names:
                return ServiceStatus("Document search (ChromaDB)", SERVICE_UNAVAILABLE, "No collection found. Run ingestion.")
            chunks = sum(client.get_collection(n).count() for n in names)
            return ServiceStatus("Document search (ChromaDB)", SERVICE_READY, f"{chunks:,} indexed chunks")
        except Exception as exc:
            return ServiceStatus("Document search (ChromaDB)", SERVICE_UNAVAILABLE, type(exc).__name__)

    @staticmethod
    def _check_ml() -> ServiceStatus:
        try:
            from agent import ml_adapter

            status = ml_adapter.get_status()
            if status.available:
                return ServiceStatus("ML risk model", SERVICE_READY, "Model loaded")
            return ServiceStatus("ML risk model", SERVICE_UNAVAILABLE, str(status.reason or "Not available")[:120])
        except Exception as exc:
            return ServiceStatus("ML risk model", SERVICE_UNKNOWN, f"Status could not be read ({type(exc).__name__})")
