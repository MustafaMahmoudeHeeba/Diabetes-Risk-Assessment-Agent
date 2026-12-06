"""LLM node: exactly one decision per iteration (call_tool, ask_user or finish)."""
from __future__ import annotations

import uuid
from typing import Any, Optional

from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig
from langchain_core.messages import AIMessage, HumanMessage

from . import grounding, ml_inputs, ml_service, ml_tool
from .llm import get_bound_model, safe_error_text
from .log import ids_from_config, log_iteration
from .prompts import build_messages
from .safety import is_greeting_or_thanks, looks_urgent, words
from .state import (
    MAX_ITERATIONS,
    current_request_user_texts,
    is_first_turn,
    latest_user_text,
    message_text,
    request_tool_history,
)
from .tools import (
    CONTROL_ACTIONS,
    ERROR_LLM_FAILED,
    REASONS_NEEDING_TOOLS,
    TOOL_REGISTRY,
)

_TOOL_CALL_BLOCK_TYPES = {"tool_call", "function_call", "tool_use", "tool_call_chunk"}


def _filter_content(content: Any, keep_id: Optional[str]) -> Any:
    """Drop tool-call blocks of removed calls from list-style content."""
    if not isinstance(content, list):
        return content
    kept = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in _TOOL_CALL_BLOCK_TYPES:
            if part.get("id") not in (None, keep_id):
                continue
        kept.append(part)
    return kept


def _filter_additional_kwargs(extra: dict, keep_id: Optional[str]) -> dict:
    """Keep provider metadata (e.g. Gemini thought signatures) for the kept call only."""
    out = {}
    for key, value in (extra or {}).items():
        if key == "tool_calls" and isinstance(value, list):
            out[key] = [v for v in value if isinstance(v, dict) and v.get("id") in (None, keep_id)]
        elif isinstance(value, dict) and "signature" in key.lower() and keep_id is not None:
            out[key] = {k: v for k, v in value.items() if k == keep_id} or value
        else:
            out[key] = value
    return out


def keep_first_tool_call(response: AIMessage) -> AIMessage:
    """Copy the ORIGINAL message (so provider metadata survives) keeping only its first tool call."""
    first = dict(response.tool_calls[0])
    if not first.get("id"):
        first["id"] = f"call_{uuid.uuid4().hex[:12]}"
    update = {
        "tool_calls": [first],
        "invalid_tool_calls": [],
        "content": _filter_content(response.content, first.get("id")),
        "additional_kwargs": _filter_additional_kwargs(response.additional_kwargs, first.get("id")),
    }
    return response.model_copy(update=update)


def _invoke_with_retry(messages: list) -> AIMessage:
    """Call the model; retry once on failure; raise the last error if both attempts fail."""
    last_exc: Optional[BaseException] = None
    for _ in range(2):
        try:
            model = get_bound_model()
            return model.invoke(messages)
        except Exception as exc:
            last_exc = exc
    assert last_exc is not None
    raise last_exc


@dataclass
class Decision:
    kind: str  # call_tool | ask_user | finish
    name: str = ""
    args: Optional[dict] = None
    reason: Optional[str] = None
    reason_code: Optional[str] = None
    response: Optional[AIMessage] = None
    question: Optional[str] = None
    from_gate: bool = False  # ask_user produced by the ML missing-input gate (no LLM/tool work was done)

    @property
    def label(self) -> str:
        if self.kind == "finish":
            return f"finish({self.reason_code or 'no reason_code'})"
        return f"{self.kind}:{self.name}" if self.name else self.kind


def parse_decision(response: AIMessage) -> Decision:
    calls = list(getattr(response, "tool_calls", None) or [])
    if not calls:  # plain text from the model counts as finish
        return Decision("finish", reason="plain text response", response=response)
    first = calls[0]
    name, args = first.get("name", ""), first.get("args") or {}
    if name == "finish":
        return Decision(
            "finish",
            reason=str(args.get("reason", ""))[:200] or None,
            reason_code=args.get("reason_code") or None,
            response=response,
        )
    if name == "ask_user":
        question = str(args.get("question") or "").strip() or message_text(response).strip()
        if not question:
            question = "Could you give me a little more detail about what you would like to know?"
        return Decision("ask_user", name, args, question=question, response=response)
    return Decision("call_tool", name, args, response=response)


# --------------------------------------------------------------------------- guards
CLARIFY_FALLBACK = (
    "I want to look this up properly, but I am not sure what you would like to know. "
    "Which diabetes topic do you mean (for example symptoms, risk factors, tests or prevention)?\n"
    "أريد أن أبحث لك بشكل صحيح لكني لم أفهم المطلوب بدقة. ما الموضوع المتعلق بالسكري الذي تريد معرفته؟"
)


@dataclass
class Problem:
    code: str
    hint: str


def _tools_used(state: dict) -> int:
    return len(state.get("tool_results") or [])


def _is_duplicate_call(decision: Decision, state: dict) -> bool:
    """True if an earlier SUCCESSFUL call of this request already covers the requested call."""
    for h in request_tool_history(list(state.get("messages") or [])):
        env = h.get("envelope") or {}
        if h["name"] != decision.name or not env.get("ok"):
            continue
        old, new = h["args"] or {}, decision.args or {}
        if decision.name == "search_health_documents":
            if grounding.similar_queries(str(old.get("query", "")), str(new.get("query", ""))):
                return True
        elif decision.name == "query_diabetes_graph":
            same_entity = (
                grounding.canonical_condition(old.get("condition")) or str(old.get("condition", "")).strip().lower()
            ) == (grounding.canonical_condition(new.get("condition")) or str(new.get("condition", "")).strip().lower())
            same_type = (old.get("query_type") or "overview") == (new.get("query_type") or "overview")
            same_rel = (old.get("related_to") or "").strip().lower() == (new.get("related_to") or "").strip().lower()
            if same_entity and same_type and same_rel:
                return True
        elif old == new:
            return True
    return False


def check_decision(decision: Decision, state: dict) -> Optional[Problem]:
    """Return a Problem when the decision breaks a rule that the LLM must not break, else None."""
    messages = list(state.get("messages") or [])
    user_text = latest_user_text(messages)
    request_texts = current_request_user_texts(messages)
    if decision.kind == "finish":
        code = decision.reason_code
        if code is None:  # older/plain-text finish: infer what it must have meant
            if _tools_used(state):
                code = "evidence_gathered"
            elif is_greeting_or_thanks(user_text):
                code = "greeting"
            elif looks_urgent(user_text):
                code = "urgent_symptoms"
        if code in REASONS_NEEDING_TOOLS or code is None:
            if not _tools_used(state):
                return Problem(
                    "no_retrieval",
                    "Your finish was rejected: no tool has been called in this request. Earlier answers in the "
                    "conversation are not evidence, and a rephrased or repeated question needs a fresh search. If "
                    "the message is a real diabetes question, call the right tool now with a complete English query. "
                    "If it is too vague or unclear, use ask_user. If it is a diagnosis/treatment request or urgent "
                    "symptoms, finish with that reason_code.",
                )
        if code in ("greeting", "thanks_or_closing") and not is_greeting_or_thanks(user_text):
            return Problem(
                "not_greeting",
                "Your finish was rejected: the message is not purely a greeting or thanks. Unclear text must not be "
                "treated as a greeting. If it contains a question, answer it with tools; if it is unclear or "
                "incomplete, use ask_user to ask what the user wants to know.",
            )
        return None
    if decision.kind == "call_tool":
        if decision.name in TOOL_REGISTRY and _is_duplicate_call(decision, state):
            return Problem(
                "duplicate_call",
                "That call duplicates an earlier successful call in this request, so it was not run. Choose a "
                "different action: a call for a part of the request not covered yet, or finish if the evidence "
                "gathered is enough.",
            )
        # A bare one/two word message at the very start of a conversation is too vague to search.
        if (
            is_first_turn(messages)
            and len(request_texts) == 1
            and not is_greeting_or_thanks(user_text)
            and len(words(user_text)) <= 2
            and not _tools_used(state)
        ):
            return Problem(
                "vague_first_message",
                "The user's message is only one or two words, which is too vague to search well. Use ask_user to "
                "ask what they would like to know about it.",
            )
    return None


def _fallback(problem: Problem, state: dict) -> Decision:
    """Last resort after a second invalid decision. Always safe: ask the user, or stop with what exists."""
    if problem.code == "duplicate_call":
        return Decision("finish", reason="duplicate call replaced by finish", reason_code="evidence_gathered")
    return Decision("ask_user", "ask_user", {}, question=CLARIFY_FALLBACK)


def _apply_ml_gate(decision: Decision, state: dict, ml_status: dict) -> tuple:
    """Check a predict_diabetes_risk call BEFORE it runs. Returns (decision, collected ml_inputs or None).

    Values collected earlier in the request are merged with the new ones and BMI is derived. If a required feature is
    missing or a value is invalid the call becomes ask_user directly (no tool call, no wasted iteration); otherwise the
    call is kept with the complete, validated arguments.
    """
    if decision.kind != "call_tool" or decision.name != ml_tool.TOOL_NAME or not ml_status.get("available"):
        return decision, None
    try:
        features = ml_service.active_features()
        result = ml_inputs.gate(decision.args or {}, state.get("ml_inputs"), features)
        if not result.ready:
            arabic = ml_inputs.is_arabic(" ".join(current_request_user_texts(list(state.get("messages") or []))))
            question = ml_inputs.build_question(result, features, arabic)
            return Decision("ask_user", "ask_user", {}, question=question, response=decision.response, from_gate=True), result.stored
        call = dict(decision.response.tool_calls[0])
        call["args"] = result.model_args
        response = decision.response.model_copy(update={"tool_calls": [call]})
        return Decision("call_tool", decision.name, result.model_args, response=response), result.stored
    except Exception:  # never block the agent: the ML tool still reports missing/invalid inputs itself
        return decision, None


# --------------------------------------------------------------------------- the node
def llm_node(state: dict, config: Optional[RunnableConfig] = None) -> dict:
    """Add 1 to the counter and choose exactly one action. Never raises."""
    count = state.get("iteration_count", 0) + 1
    thread_id, request_id = ids_from_config(config)
    try:
        messages = list(state.get("messages") or [])
        user_text = latest_user_text(messages)

        # Deterministic safety net: urgent symptom wording never waits for the LLM.
        if count == 1 and looks_urgent(user_text):
            log_iteration(count, "finish", None, None, "safety net: urgent symptom wording (urgent_symptoms)", thread_id, request_id)
            return {"iteration_count": count, "next_action": "finish", "finish_reason": "urgent_symptoms", "status": "running"}

        try:
            ml_status = ml_tool.status_for_prompt()
        except Exception:
            ml_status = {"available": False, "reason": "status unknown", "inputs": []}
        prompt_messages = build_messages(state, ml_status)
        controller_notes: list = []
        decision: Optional[Decision] = None
        collected: Optional[dict] = None  # ML inputs gathered by the gate (kept in the state)
        for attempt in range(2):
            try:
                response = _invoke_with_retry(prompt_messages)
            except Exception as exc:
                text = f"{ERROR_LLM_FAILED}: {safe_error_text(exc)}"
                log_iteration(count, "finish", None, None, text, thread_id, request_id)
                return {"iteration_count": count, "next_action": "finish", "error": text, "status": "running"}
            decision, gathered = _apply_ml_gate(parse_decision(response), state, ml_status)
            collected = gathered if gathered is not None else collected
            problem = check_decision(decision, state)
            if problem is None:
                break
            controller_notes.append(f"{decision.label} rejected: {problem.code}")
            if attempt == 0:  # one corrective re-prompt inside the SAME iteration
                prompt_messages = prompt_messages + [HumanMessage(content=f"[Controller note] {problem.hint}")]
                continue
            decision = _fallback(problem, state)
            controller_notes.append(f"replaced by {decision.label}")
        assert decision is not None
        note = (" [controller: " + "; ".join(controller_notes) + "]") if controller_notes else ""

        if decision.kind == "finish":
            code = decision.reason_code
            if code is None:
                code = "evidence_gathered" if _tools_used(state) else (
                    "greeting" if is_greeting_or_thanks(user_text) else ("urgent_symptoms" if looks_urgent(user_text) else None)
                )
            reason = ((decision.reason or "") + f" ({code})" + note)[:300]
            log_iteration(count, "finish", None, None, reason, thread_id, request_id)
            return {"iteration_count": count, "next_action": "finish", "finish_reason": code, "status": "running"}
        if decision.kind == "ask_user":
            question = decision.question or CLARIFY_FALLBACK
            log_iteration(count, "ask_user", None, None, ((note.strip() + " ") + question)[:400], thread_id, request_id)
            if decision.from_gate:  # a deterministic question for missing ML inputs does not use up an iteration
                count -= 1
            update = {
                "iteration_count": count,
                "next_action": "ask_user",
                "question": question,
                "status": "waiting_for_user" if count < MAX_ITERATIONS else "running",
                "messages": [AIMessage(content=question)],  # plain text, no tool calls
            }
            if collected is not None:
                update["ml_inputs"] = collected
            return update
        # Registry tool (or an unknown name, which the tool node reports as unknown_tool).
        assert decision.response is not None
        kept = keep_first_tool_call(decision.response)
        existing_ids = {m.id for m in (state.get("messages") or []) if getattr(m, "id", None)}
        if kept.id in existing_ids:  # a repeated message id would overwrite history instead of appending
            kept = kept.model_copy(update={"id": None})
        update = {"iteration_count": count, "next_action": "call_tool", "status": "running", "messages": [kept]}
        if collected is not None:
            update["ml_inputs"] = collected
        return update
    except Exception as exc:  # defensive: no node raises to its caller
        text = f"{ERROR_LLM_FAILED}: {safe_error_text(exc)}"
        return {"iteration_count": count, "next_action": "finish", "error": text, "status": "running"}


assert set(CONTROL_ACTIONS) == {"ask_user", "finish"}
