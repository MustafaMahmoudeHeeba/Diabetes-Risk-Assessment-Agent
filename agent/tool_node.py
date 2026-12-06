"""Safe tool execution (run_tool_safely) and the LangGraph tool node."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any, Optional

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from . import tools as tools_mod
from .log import ids_from_config, log_iteration
from .state import MAX_ITERATIONS
from .tools import (
    ERROR_INVALID_INPUT,
    ERROR_TOOL_FAILED,
    ERROR_UNKNOWN_TOOL,
    TOOL_REGISTRY,
    ToolFailure,
    envelope,
)


def _fail(name: str, code: str, message: str) -> dict:
    return envelope(name, False, None, [], {"code": code, "message": message})


def _jsonable(env: dict) -> dict:
    """Guarantee the envelope is JSON-serializable."""
    return json.loads(json.dumps(env, default=str))


def run_tool_safely(name: str, args: dict) -> dict:
    """Validate and run one tool. ALWAYS returns an envelope and never raises."""
    name = name if isinstance(name, str) else str(name)
    try:
        spec = TOOL_REGISTRY.get(name)
        if spec is None:
            return _fail(
                name,
                ERROR_UNKNOWN_TOOL,
                f"Unknown tool '{name}'. Available tools: {', '.join(TOOL_REGISTRY)}.",
            )
        if not isinstance(args, dict):
            return _fail(name, ERROR_INVALID_INPUT, "Tool arguments must be an object of named fields.")
        allowed = set(spec.args_schema.model_fields)
        unexpected = sorted(set(args) - allowed)
        if unexpected:
            return _fail(name, ERROR_INVALID_INPUT, f"Unexpected field(s): {', '.join(unexpected)}.")
        try:
            validated = spec.args_schema(**args)
        except ValidationError as exc:
            problems = []
            for err in exc.errors():
                field = ".".join(str(p) for p in err.get("loc", ())) or "input"
                problems.append(f"{field}: {err.get('msg', 'invalid')}")
            return _fail(name, ERROR_INVALID_INPUT, "Invalid input - " + "; ".join(problems))
        kwargs = validated.model_dump()
        executor = ThreadPoolExecutor(max_workers=1)
        try:
            future = executor.submit(spec.func, **kwargs)
            data, sources = future.result(timeout=tools_mod.TOOL_TIMEOUT_SECONDS)
        except FutureTimeout:
            return _fail(name, ERROR_TOOL_FAILED, f"Tool timed out after {tools_mod.TOOL_TIMEOUT_SECONDS:g} seconds.")
        finally:
            executor.shutdown(wait=False)
        return _jsonable(envelope(name, True, data, sources, None))
    except ToolFailure as exc:
        return _fail(name, exc.code, exc.message)
    except Exception as exc:  # any tool crash, service down, or unexpected bug
        return _fail(name, ERROR_TOOL_FAILED, f"{type(exc).__name__}: {str(exc)[:300]}")


def _pending_call(state: dict) -> tuple:
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    if isinstance(last, AIMessage) and last.tool_calls:
        call = last.tool_calls[0]
        return call.get("name", ""), call.get("args") or {}, call.get("id")
    return None, None, None


def tool_node(state: dict, config: Optional[RunnableConfig] = None) -> dict:
    """Run the single pending tool call, append one result and one matching ToolMessage, log it."""
    try:
        name, args, call_id = _pending_call(state)
        count = state.get("iteration_count", 0)
        thread_id, request_id = ids_from_config(config)
        if name is None:
            env = _fail("unknown", ERROR_TOOL_FAILED, "No pending tool call was found.")
            log_iteration(count, "unknown", None, env, None, thread_id, request_id)
            return {"tool_results": list(state.get("tool_results") or []) + [env], "next_action": "finish"}
        env = run_tool_safely(name, args)
        log_iteration(count, name, args, env, None, thread_id, request_id)
        return {
            "tool_results": list(state.get("tool_results") or []) + [env],
            "messages": [ToolMessage(content=json.dumps(env, default=str), tool_call_id=call_id, name=name)],
        }
    except Exception as exc:  # defensive: no node raises to its caller
        env = _fail("unknown", ERROR_TOOL_FAILED, f"{type(exc).__name__}: {str(exc)[:200]}")
        return {"tool_results": list(state.get("tool_results") or []) + [env], "next_action": "finish"}
