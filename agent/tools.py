from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from . import grounding, ml_tool

MAX_PASSAGE_CHARS = 2000  # trim very long passages before they reach the LLM (thresholds can sit late in a chunk)
TOOL_TIMEOUT_SECONDS = float(os.getenv("AGENT_TOOL_TIMEOUT", "30"))
# Optional distance cut-off. The meaning of "distance" belongs to the RAG module, so nothing is filtered
# on distance unless this env var is set (smaller distance = closer match).
RAG_MAX_DISTANCE = os.getenv("RAG_MAX_DISTANCE")

ERROR_UNKNOWN_TOOL = "unknown_tool"
ERROR_INVALID_INPUT = "invalid_input"
ERROR_TOOL_FAILED = "tool_failed"
ERROR_LLM_FAILED = "llm_failed"

# Reason codes the LLM must give when it chooses `finish` (checked by llm_node).
FinishReason = Literal[
    "evidence_gathered",  # tools were used and their results are enough to answer (or to state what is missing)
    "no_evidence_found",  # tools were used and found nothing relevant
    "greeting",  # the message is ONLY a greeting
    "thanks_or_closing",  # the message is ONLY thanks / goodbye
    "out_of_scope",  # clearly not about diabetes education
    "diagnosis_or_treatment_request",  # asks for a personal diagnosis, treatment, medicine or dose
    "urgent_symptoms",  # severe symptoms right now
]
REASONS_NEEDING_TOOLS = frozenset({"evidence_gathered", "no_evidence_found"})
REASONS_WITHOUT_TOOLS = frozenset(
    {"greeting", "thanks_or_closing", "out_of_scope", "diagnosis_or_treatment_request", "urgent_symptoms"}
)


class ToolFailure(Exception):
    """Raised by a wrapper to report a failure with an envelope error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# --------------------------------------------------------------------------- schemas
class SearchHealthDocumentsInput(BaseModel):
    query: str = Field(..., min_length=3, max_length=500, description="Search query in English.")
    top_k: int = Field(4, ge=1, le=8, description="Number of passages to return (1-8). Use 6-8 for comparisons or detailed explanations.")


class QueryDiabetesGraphInput(BaseModel):
    condition: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description='Condition name, e.g. "type 1 diabetes", "type 2 diabetes", "prediabetes", "DKA", "hypoglycemia".',
    )
    query_type: Literal["symptoms", "risk_factors", "screening_tests", "overview"] = Field(
        "overview",
        description="symptoms | risk_factors | screening_tests | overview (all relationships).",
    )
    related_to: Optional[str] = Field(
        None,
        max_length=100,
        description=(
            "Optional. For 'relationship between A and B' questions: put A in `condition` (query_type overview) "
            "and B here; the result then says whether B appears among A's relationships."
        ),
    )


class AskUserInput(BaseModel):
    question: str = Field(..., description="One short question for the user, in the user's language.")


class FinishInput(BaseModel):
    reason: str = Field(..., description="Very short reason why no more tools or questions are needed.")
    reason_code: FinishReason = Field(
        ...,
        description=(
            "Why you are finishing. evidence_gathered / no_evidence_found are allowed ONLY after at least one "
            "tool call in this request. greeting / thanks_or_closing ONLY for a message that is nothing but a "
            "greeting or thanks. Unclear text is NOT a greeting: use ask_user."
        ),
    )


# --------------------------------------------------------------------------- spec
@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_schema: type
    func: Optional[Callable[..., Tuple[Any, List[dict]]]] = None


def _truncate(text: str, limit: int = MAX_PASSAGE_CHARS) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --------------------------------------------------------------------------- RAG
def _resolve_rag() -> Callable[..., Any]:
    from rag.retrieval import retrieve_diabetes_info  # existing module

    return retrieve_diabetes_info


def _first_present(mapping: dict, keys: Tuple[str, ...]) -> Any:
    for key in keys:
        if mapping.get(key) is not None:
            return mapping[key]
    return None


def _normalize_passage(item: Any) -> Optional[dict]:
    """Map one retrieved chunk to {text, source, locator, distance}. Never invents values."""
    if isinstance(item, str):
        return {"text": _truncate(item), "source": "unknown", "locator": "", "distance": None}
    if not isinstance(item, dict):
        return None
    meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    text = _first_present(item, ("text", "content", "page_content", "document", "chunk"))
    if not text:
        return None
    source = (
        _first_present(item, ("source", "source_document", "title", "file_name", "filename"))
        or _first_present(meta, ("source", "source_document", "title", "file_name", "filename", "document"))
        or "unknown"
    )
    page = _first_present(item, ("page", "page_number", "locator")) or _first_present(
        meta, ("page", "page_number", "source_page", "locator")
    )
    chunk = _first_present(item, ("chunk_id", "chunk_index")) or _first_present(meta, ("chunk_id", "chunk_index"))
    locator = str(page) if page is not None else (f"chunk {chunk}" if chunk is not None else "")
    if page is not None and str(page).isdigit():
        locator = f"page {page}"
    distance = _first_present(item, ("distance", "score"))
    return {"text": _truncate(text), "source": str(source), "locator": locator, "distance": distance}


def search_health_documents(query: str, top_k: int = 4) -> Tuple[dict, List[dict]]:
    """Wrap rag.retrieval.retrieve_diabetes_info (statuses: ok, no_relevant_results, error).

    On top of the module's own result this adds a RELEVANCE GATE: if the retrieved passages together do
    not mention enough of the query's specific terms (e.g. "prostate"), the result is reported as
    ``no_relevant_results`` so unrelated text can never be presented as evidence.
    """
    raw = _resolve_rag()(query, top_k)
    if isinstance(raw, dict):
        status = str(raw.get("status", "ok"))
        items = _first_present(raw, ("results", "chunks", "documents", "passages", "matches", "items")) or []
        message = raw.get("message")
    elif isinstance(raw, list):
        status, items, message = "ok", raw, None
    else:
        raise ToolFailure(ERROR_TOOL_FAILED, "Retrieval returned an unexpected result type.")
    if status == "error":
        raise ToolFailure(ERROR_TOOL_FAILED, str(message or "Document search reported an error."))
    if status not in ("ok", "no_relevant_results"):
        raise ToolFailure(ERROR_TOOL_FAILED, f"Document search returned unexpected status '{status}'.")
    passages = [p for p in (_normalize_passage(i) for i in items) if p]
    if RAG_MAX_DISTANCE:
        try:
            cutoff = float(RAG_MAX_DISTANCE)
            passages = [p for p in passages if p["distance"] is None or float(p["distance"]) <= cutoff]
        except ValueError:
            pass
    if status == "no_relevant_results":
        passages = []

    unmatched: List[str] = []
    gate_message: Optional[str] = None
    if passages:
        rel = grounding.assess_relevance([p["text"] for p in passages], query)
        unmatched = rel["unmatched"]
        if rel["relevant"]:
            for p, matched in zip(passages, rel["per_passage"]):
                p["matched_terms"] = matched
        else:  # nothing retrieved talks about the asked topic
            gate_message = (
                "The retrieved passages do not mention the requested topic "
                f"(not found: {', '.join(unmatched)}), so they were discarded as unrelated."
            )
            passages = []

    seen, sources = set(), []
    for p in passages:
        key = (p["source"], p["locator"])
        if key not in seen:
            seen.add(key)
            sources.append({"title": p["source"], "locator": p["locator"]})
    data: Dict[str, Any] = {
        "status": status if passages or status != "ok" else "no_relevant_results",
        "query": query,
        "passages": passages,
    }
    if unmatched:
        data["unmatched_query_terms"] = unmatched
    if not passages:
        data["message"] = str(gate_message or message or "No relevant passages were found in the documents.")
    return data, sources


# --------------------------------------------------------------------------- graph
_DEFAULT_RELATION = {
    "symptoms": "HAS_SYMPTOM",
    "risk_factors": "HAS_RISK_FACTOR",
    "screening_tests": "TESTED_BY",
}

# Only names that are VERIFIED to exist in the graph schema are normalised; everything else passes unchanged.
_CONDITION_ALIASES = {
    "type 1 diabetes": {"type 1", "type1", "type i", "t1d", "t1dm", "type one", "type 1 diabetes mellitus",
                        "type i diabetes", "type one diabetes"},
    "type 2 diabetes": {"type 2", "type2", "type ii", "t2d", "t2dm", "type two", "type 2 diabetes mellitus",
                        "type ii diabetes", "type two diabetes"},
    "prediabetes": {"pre diabetes", "pre-diabetes", "prediabetic", "pre diabetic"},
}


def normalize_condition(condition: str) -> str:
    """Map common spellings of the three verified conditions to the canonical graph name."""
    cleaned = " ".join(str(condition).replace("_", " ").lower().split())
    for canonical, aliases in _CONDITION_ALIASES.items():
        if cleaned == canonical or cleaned in aliases:
            return canonical
    return str(condition).strip()


def _resolve_graph() -> Callable[..., Any]:
    from knowledge_graph.queries import query_diabetes_graph  # existing module

    return query_diabetes_graph


def query_diabetes_graph(condition: str, query_type: str = "overview", related_to: Optional[str] = None) -> Tuple[dict, List[dict]]:
    """Wrap knowledge_graph.queries.query_diabetes_graph.

    ok / no_data / not_found / ambiguous are returned as SUCCESSFUL envelopes whose
    ``data.status`` tells the LLM what happened (no_data and not_found are not tool
    failures: the LLM can fall back to the document search). invalid_input and error
    become failures.

    ``related_to`` (optional, agent side only): marks which returned relationships involve that second entity
    and reports ``related_matches`` so "relationship between A and B" questions get a definite answer.
    """
    graph_fn = _resolve_graph()
    canonical = normalize_condition(condition)
    raw = graph_fn(canonical, query_type)
    if canonical != str(condition).strip() and isinstance(raw, dict) and raw.get("status") == "not_found":
        raw = graph_fn(str(condition).strip(), query_type)  # the original spelling may be what the graph knows
    if not isinstance(raw, dict):
        raise ToolFailure(ERROR_TOOL_FAILED, "Graph query returned an unexpected result type.")
    status = str(raw.get("status", ""))
    message = raw.get("message")
    if status == "invalid_input":
        raise ToolFailure(ERROR_INVALID_INPUT, str(message or "The graph rejected the input."))
    if status == "error" or status not in ("ok", "no_data", "not_found", "ambiguous"):
        raise ToolFailure(ERROR_TOOL_FAILED, str(message or f"Graph query failed (status '{status or 'missing'}')."))
    resolved = raw.get("condition") if isinstance(raw.get("condition"), dict) else None
    entity = (resolved or {}).get("name") or canonical
    related_anchors = grounding.anchor_terms(related_to) if related_to else []
    relationships, sources, seen = [], [], set()
    related_matches: List[dict] = []
    for row in raw.get("results") or []:
        if not isinstance(row, dict):
            continue
        relation = row.get("relationship") or _DEFAULT_RELATION.get(query_type, "RELATED_TO")
        other = row.get("name")
        outgoing = row.get("direction", "outgoing") != "incoming"
        rel = {
            "source": entity if outgoing else other,
            "relation": relation,
            "target": other if outgoing else entity,
            "direction": row.get("direction", "outgoing"),
            "label": row.get("label"),
            "source_document": row.get("source_document"),
            "source_page": row.get("source_page"),
            "supporting_evidence": row.get("supporting_evidence"),
            "needs_verification": row.get("needs_verification"),
        }
        if related_to:
            hits = grounding.matched_anchors(str(other or ""), related_anchors) if related_anchors else []
            rel["matches_related_to"] = bool(related_anchors) and len(hits) == len(related_anchors)
            if rel["matches_related_to"]:
                related_matches.append({"relation": relation, "other": other})
        relationships.append(rel)
        doc = row.get("source_document")
        if doc:
            locator = f"page {row['source_page']}" if row.get("source_page") not in (None, "") else ""
            if (doc, locator) not in seen:
                seen.add((doc, locator))
                sources.append({"title": str(doc), "locator": locator})
    data: Dict[str, Any] = {
        "status": status,
        "entity": entity,
        "query_type": raw.get("query_type", query_type),
        "count": len(relationships),
        "relationships": relationships,
    }
    if related_to:
        data["related_to"] = related_to
        data["related_matches"] = related_matches
    if message:
        data["message"] = message
    if raw.get("candidates"):
        data["candidates"] = raw["candidates"]
    return data, sources


# --------------------------------------------------------------------------- ML
def predict_diabetes_risk(**ml_inputs: Any) -> Tuple[dict, List[dict]]:
    """Wrap ml_tool.predict_diabetes_risk. ``unavailable`` / ``missing_inputs`` are successful results."""
    try:
        return ml_tool.predict_diabetes_risk(**{k: v for k, v in ml_inputs.items() if v is not None})
    except ml_tool.MLToolError as exc:
        raise ToolFailure(exc.code, exc.message) from exc


# --------------------------------------------------------------------------- registry
TOOL_REGISTRY: Dict[str, ToolSpec] = {
    "search_health_documents": ToolSpec(
        name="search_health_documents",
        description=(
            "Semantic search over the diabetes health-education document collection. Returns passages with their "
            "document name and page. Use for explanations, definitions, symptoms, risk factors, prevention, "
            "complications, diagnostic criteria and thresholds, comparisons, recommendations and any fact or "
            "number. Also use it to explain what the graph returned, or when the graph has no data. Write a "
            "focused English query. Do not use for personal risk estimates or greetings."
        ),
        args_schema=SearchHealthDocumentsInput,
        func=search_health_documents,
    ),
    "query_diabetes_graph": ToolSpec(
        name="query_diabetes_graph",
        description=(
            "Look up structured relationships in the diabetes knowledge graph for ONE named condition per call "
            "(symptoms, risk_factors, screening_tests, or overview of all relationships). Use it FIRST for "
            "questions about relationships, links, 'what is connected to / leads to / causes', or lists of "
            "entities of one condition. The condition must be specific (type 1 diabetes, type 2 diabetes, "
            "prediabetes, DKA, hypoglycemia...); plain 'diabetes' is ambiguous. For 'relationship between A and B' "
            "put A in `condition` and B in `related_to`. For several conditions call it once per condition. "
            "If status is no_data or not_found, try overview once or use search_health_documents."
        ),
        args_schema=QueryDiabetesGraphInput,
        func=query_diabetes_graph,
    ),
    ml_tool.TOOL_NAME: ToolSpec(
        name=ml_tool.TOOL_NAME,
        description=ml_tool.TOOL_DESCRIPTION,
        args_schema=ml_tool.PredictDiabetesRiskInput,
        func=predict_diabetes_risk,
    ),
}

# Control actions are offered to the LLM but are NOT tools and never run in the tool node.
CONTROL_ACTIONS: Dict[str, ToolSpec] = {
    "ask_user": ToolSpec(
        name="ask_user",
        description=(
            "Ask the user ONE short clarifying question when the request is too vague, unclear or ambiguous to "
            "search (a single topic word such as 'sugar', an unclear phrase, a follow-up whose subject is not "
            "clear, a general-health question outside diabetes). Never guess what the user meant."
        ),
        args_schema=AskUserInput,
    ),
    "finish": ToolSpec(
        name="finish",
        description=(
            "Stop and let the final-answer step respond. Use when the tool results are enough, for a pure "
            "greeting/thanks, out-of-scope or diagnosis/treatment requests, and immediately for urgent symptoms. "
            "You MUST give a reason_code; evidence reasons are only valid after a tool call in this request."
        ),
        args_schema=FinishInput,
    ),
}


def envelope(
    tool: str,
    ok: bool,
    data: Any = None,
    sources: Optional[List[dict]] = None,
    error: Optional[dict] = None,
) -> dict:
    """Build the contract result envelope."""
    return {"tool": tool, "ok": ok, "data": data, "sources": sources or [], "error": error}
