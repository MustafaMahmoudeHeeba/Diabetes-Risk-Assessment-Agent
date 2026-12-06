"""LangGraph workflow, routing and the run_agent entry point."""
from __future__ import annotations

import threading
import uuid
from typing import Any, Callable, Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from . import final_node as _final_mod
from . import llm_node as _llm_mod
from . import tool_node as _tool_mod
from .state import MAX_ITERATIONS, RECURSION_LIMIT, AgentState, limit_reached, new_turn


def route_after_llm(state: dict) -> str:
    action = state.get("next_action")
    count = state.get("iteration_count", 0)
    if action == "call_tool":
        return "tool_node"
    if action == "ask_user" and count < MAX_ITERATIONS:
        return "end"
    return "final_response"  # finish, ask_user at the limit, or anything unexpected


def route_after_tool(state: dict) -> str:
    if state.get("next_action") == "finish":  # defensive: tool node could not run
        return "final_response"
    return "llm_node" if state.get("iteration_count", 0) < MAX_ITERATIONS else "final_response"


def build_graph(
    llm_node: Optional[Callable] = None,
    tool_node: Optional[Callable] = None,
    final_node: Optional[Callable] = None,
    checkpointer: Any = None,
):
    """Compile the graph. Nodes can be replaced with fakes for tests."""
    builder = StateGraph(AgentState)
    builder.add_node("llm_node", llm_node or _llm_mod.llm_node)
    builder.add_node("tool_node", tool_node or _tool_mod.tool_node)
    builder.add_node("final_response", final_node or _final_mod.final_response_node)
    builder.add_edge(START, "llm_node")
    builder.add_conditional_edges(
        "llm_node", route_after_llm, {"tool_node": "tool_node", "final_response": "final_response", "end": END}
    )
    builder.add_conditional_edges(
        "tool_node", route_after_tool, {"llm_node": "llm_node", "final_response": "final_response"}
    )
    builder.add_edge("final_response", END)
    return builder.compile(checkpointer=checkpointer)


_GRAPH = None
_GRAPH_LOCK = threading.Lock()


def get_graph():
    """Process-wide compiled graph with in-memory conversation memory."""
    global _GRAPH
    with _GRAPH_LOCK:
        if _GRAPH is None:
            _GRAPH = build_graph(checkpointer=InMemorySaver())
        return _GRAPH


def reset_graph() -> None:
    """Drop the cached graph and all in-memory conversations (used by tests)."""
    global _GRAPH
    with _GRAPH_LOCK:
        _GRAPH = None


def run_agent(user_text: str, thread_id: str, is_reply: bool = False) -> dict:
    """Run one request or reply. Returns {"status", "message", "iterations", "limit_reached"}."""
    graph = get_graph()
    request_id = uuid.uuid4().hex[:12]
    config = {
        "configurable": {"thread_id": thread_id, "request_id": request_id},
        "recursion_limit": RECURSION_LIMIT,
    }
    try:
        if is_reply:  # a reply only makes sense while the thread is waiting for the user
            snapshot = graph.get_state(config)
            values = getattr(snapshot, "values", None) or {}
            if values.get("status") != "waiting_for_user":
                is_reply = False
        graph.invoke(new_turn(user_text, is_reply), config)
        values = graph.get_state(config).values or {}
        status = values.get("status", "finished")
        message = values.get("question") if status == "waiting_for_user" else values.get("final_answer")
        return {
            "status": status,
            "message": message or "",
            "iterations": values.get("iteration_count", 0),
            "limit_reached": limit_reached(values),
        }
    except Exception as exc:  # last-resort guard: the CLI must never see a stack trace
        return {
            "status": "error",
            "message": f"Sorry, the agent hit an unexpected problem ({type(exc).__name__}). Please try again.",
            "iterations": 0,
            "limit_reached": False,
        }
