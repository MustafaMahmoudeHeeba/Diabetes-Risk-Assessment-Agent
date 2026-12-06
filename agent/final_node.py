from __future__ import annotations

from typing import List, Optional

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from . import grounding, ml_tool
from .llm import get_plain_model
from .prompts import DISCLAIMER, build_final_messages
from .safety import URGENT_NOTICE
from .state import (
    FINAL_KIND,
    MAX_ITERATIONS,
    latest_user_text,
    limit_reached,
    message_text,
    request_tool_history,
    current_request_user_texts,
)

_CLOSING_REPLIES = {
    "greeting": "Hello! I can explain diabetes topics using the health documents and the knowledge graph. What would you like to know?",
    "thanks_or_closing": "You're welcome! Ask me anything else about diabetes whenever you like.",
}


def _template_answer(state: dict, limit: bool, evidence: list, notes: List[str]) -> str:
    """Plain, LLM-free summary of the evidence (used when the LLM failed or returned nothing)."""
    lines: List[str] = []
    code = state.get("finish_reason")
    if state.get("error"):
        lines.append(
            "I could not reach the language model, so I cannot write a full answer right now. "
            "Please try again in a moment."
        )
    elif code in _CLOSING_REPLIES:
        lines.append(_CLOSING_REPLIES[code])
    elif code == "diagnosis_or_treatment_request":
        lines.append(
            "I can't diagnose conditions or advise on treatment or medicine. Please talk to a doctor about testing "
            "and treatment. I can explain general diabetes information if you like."
        )
    elif code == "out_of_scope":
        lines.append("I help with diabetes education. Ask me a question about diabetes and I will look it up.")
    for e in evidence:
        if e["type"] == "document_passage":
            lines.append(f"- Document passage ({e.get('source')}, {e.get('page') or 'no page'}): {str(e.get('text', ''))[:300]}")
        elif e["type"] == "graph_relationship":
            lines.append(f"- Graph: {e.get('statement')}")
    if not lines and not state.get("error"):
        lines.append("I did not find anything to report for this request.")
    if limit:
        lines.append(f"I reached the maximum of {MAX_ITERATIONS} steps, so some questions may be unresolved.")
    return "\n".join(lines)


def final_response_node(state: dict, config: Optional[RunnableConfig] = None) -> dict:
    """Write the answer. Never raises; falls back to a template when the LLM fails."""
    try:
        limit = limit_reached(state)
        results = list(state.get("tool_results") or [])
        messages = list(state.get("messages") or [])
        code = state.get("finish_reason")
        user_text = " ".join(current_request_user_texts(messages)) or latest_user_text(messages)
        evidence = grounding.build_evidence(results)
        notes = grounding.retrieval_notes(results, request_tool_history(messages), user_text, evidence)
        try:
            ml_status = ml_tool.status_for_prompt()
        except Exception:
            ml_status = {}
        requested_orgs = grounding.organizations_in_text(user_text)

        body, unanswered, source_lines, source_heading = "", [], [], "Sources:"
        used_llm = False
        if not state.get("error"):
            try:
                reply = get_plain_model().invoke(
                    build_final_messages(state, limit, evidence, notes, ml_status, requested_orgs)
                )
                raw_text = message_text(reply).strip()
                parsed = grounding.parse_final_json(raw_text)
                if parsed is not None:
                    used_llm = True
                    raw_answer = parsed["answer"].strip()
                    unanswered = parsed["unanswered_parts"]
                    body, source_lines = grounding.render_citations(raw_answer, evidence)
                    cited_ids = grounding.ids_in_text(raw_answer)
                    # Attribution check: an organization named in the answer must be verified on cited evidence.
                    cited_orgs = grounding.cited_organizations(raw_answer, evidence, cited_ids)
                    for org in grounding.organizations_in_text(body):
                        if org not in cited_orgs:
                            notes.append(
                                f"The answer mentions {org}, but none of the cited sources is identifiable as {org} "
                                "(organizations are identified from document names only)."
                            )
                    if evidence and not source_lines and code in ("evidence_gathered", None) and raw_answer and not unanswered:
                        # Answer used evidence but linked no statement to it: show what was retrieved, labelled as such.
                        source_lines = grounding.retrieved_source_lines(evidence)
                        source_heading = "Retrieved documents (not matched to individual statements):"
                elif raw_text:  # not JSON: keep the text but do NOT pretend sources were matched
                    used_llm = True
                    body = raw_text
                    source_lines = grounding.retrieved_source_lines(evidence)
                    source_heading = "Retrieved documents (not matched to individual statements):"
            except Exception:
                body = ""
        if not body and not used_llm:
            body = _template_answer(state, limit, evidence, notes)
            source_lines = grounding.retrieved_source_lines(evidence) if evidence else []
            source_heading = "Retrieved documents (not matched to individual statements):"
        elif limit and "maximum" not in body.lower():
            body += f"\n\n(I reached the maximum of {MAX_ITERATIONS} steps for this request.)"

        parts = []
        if code == "urgent_symptoms":
            parts.append(URGENT_NOTICE)
        if body:
            parts.append(body)
        if unanswered:
            parts.append("Not available in the knowledge base:\n" + "\n".join(f"- {u}" for u in unanswered))
        if notes and code not in ("greeting", "thanks_or_closing", "diagnosis_or_treatment_request", "urgent_symptoms", "out_of_scope"):
            parts.append("Retrieval notes:\n" + "\n".join(f"- {n}" for n in notes))
        if source_lines:
            parts.append(source_heading + "\n" + "\n".join(source_lines))
        history_body = "\n\n".join(p for p in parts if p and not p.startswith(("Sources:", "Retrieved documents", "Retrieval notes:")))
        parts.append(DISCLAIMER)
        answer = "\n\n".join(p for p in parts if p)
    except Exception as exc:  # defensive
        answer = f"Sorry, something went wrong while writing the answer ({type(exc).__name__}).\n\n{DISCLAIMER}"
        history_body = ""
    return {
        "final_answer": answer,
        "status": "finished",
        "messages": [AIMessage(content=answer, additional_kwargs={"kind": FINAL_KIND, "body": history_body})],
    }
