"""Knowledge-graph query tool (independent of LangGraph / Ollama).

query_diabetes_graph() follows section 6 of
neo4j/data/Neo4j_Implementation_Specification.pdf: read-only, fixed
parameterized Cypher only, JSON-serializable result, never raises.

Additions on top of the spec (all additive, no spec field was removed):
  * results also carry `description` and `source_url`
  * `condition` also carries `description`
  * a Mechanism node (e.g. "Insulin Resistance") can be looked up by name
  * `relationship_notes` explains how the agent must read special relationship types
"""
import re
from typing import Any, Dict, List, Optional

from neo4j import Query

from knowledge_graph.connection import read_session

QUERY_TIMEOUT_SECONDS = 10
MAX_RESULTS = 50

# ---- fixed Cypher. Never build Cypher from LLM text. ----
_MATCH_NODE = (
    "MATCH (c) WHERE (c:Condition OR c:Mechanism) "
    "AND toLower(c.name) = toLower($condition_name) "
)
_RETURN = (
    "RETURN type(r) AS relationship, "
    "CASE WHEN startNode(r) = c THEN 'outgoing' ELSE 'incoming' END AS direction, "
    "labels(n)[0] AS label, n.node_id AS node_id, n.name AS name, "
    "n.description AS description, "
    "r.source_document AS source_document, r.source_page AS source_page, "
    "r.source_url AS source_url, r.supporting_evidence AS supporting_evidence, "
    "r.needs_verification AS needs_verification "
    f"ORDER BY relationship, direction, node_id LIMIT {MAX_RESULTS}"
)

CYPHER_BY_TYPE = {
    "symptoms": _MATCH_NODE + "MATCH (c)-[r:HAS_SYMPTOM]->(n:Symptom) " + _RETURN,
    # includes: Condition-HAS_RISK_FACTOR->RiskFactor, RiskFactor-CAN_CAUSE->Condition,
    # Condition-MORE_COMMON_IN->RiskFactor (age), Condition-HAS_BIOMARKER->RiskFactor
    "risk_factors": _MATCH_NODE
    + "MATCH (c)-[r:HAS_RISK_FACTOR|CAN_CAUSE|MORE_COMMON_IN|HAS_BIOMARKER]-(n:RiskFactor) " + _RETURN,
    # laboratory tests (TESTED_BY) and the risk questionnaire (ASSESSED_BY)
    "screening_tests": _MATCH_NODE
    + "MATCH (c)-[r:TESTED_BY|ASSESSED_BY]->(n:ScreeningTest) " + _RETURN,
    "overview": _MATCH_NODE + "MATCH (c)-[r]-(n) " + _RETURN,
}

CYPHER_RESOLVE = (
    "MATCH (c) WHERE (c:Condition OR c:Mechanism) AND toLower(c.name) = toLower($n) "
    "RETURN c.node_id AS node_id, c.name AS name, c.description AS description"
)
CYPHER_ALL_NAMES = (
    "MATCH (c) WHERE c:Condition OR c:Mechanism "
    "RETURN c.node_id AS node_id, c.name AS name ORDER BY c.node_id"
)

VALID_QUERY_TYPES = tuple(CYPHER_BY_TYPE)

# How the agent must interpret special relationship types.
RELATIONSHIP_NOTES = {
    "ASSOCIATED_WITH": "Co-occurrence only: do not say one condition causes the other.",
    "ASSESSED_BY": "A risk-assessment questionnaire, NOT a laboratory test.",
    "MORE_COMMON_IN": "An age-related association, not a direct cause.",
    "HAS_BIOMARKER": "An autoimmune marker found by a blood test, not a conventional risk factor.",
    "CAN_CAUSE": "The risk factor can cause the condition (direction: risk factor -> condition).",
    "CONTRIBUTES_TO": "A biological mechanism that plays a role in how the condition develops.",
    "TESTED_BY": "Blood tests that diagnose diabetes in general; they cannot show which TYPE of diabetes.",
}

# normalized input -> exact node name in the graph
ALIASES = {
    "hypoglycemia": "Hypoglycemia",
    "low blood glucose": "Hypoglycemia",
    "low blood sugar": "Hypoglycemia",
    "t1d": "Type 1 diabetes",
    "type 1": "Type 1 diabetes",
    "t2d": "Type 2 diabetes",
    "type 2": "Type 2 diabetes",
    "pre-diabetes": "Prediabetes",
    "dka": "Diabetic ketoacidosis (DKA)",
    "ketoacidosis": "Diabetic ketoacidosis (DKA)",
    "diabetic ketoacidosis": "Diabetic ketoacidosis (DKA)",
    "lada": "Latent autoimmune diabetes in adults (LADA)",
    "insulin resistant": "Insulin Resistance",
}
AMBIGUOUS = {"diabetes": ["Type 1 diabetes", "Type 2 diabetes", "Prediabetes"]}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _result(status: str, message: str, condition=None, query_type=None,
            results: Optional[List[dict]] = None, candidates: Optional[List[str]] = None,
            notes: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    results = results or []
    out = {
        "status": status,
        "condition": condition,
        "query_type": query_type,
        "count": len(results),
        "results": results,
        "message": message,
    }
    if candidates is not None:
        out["candidates"] = candidates
    if notes:
        out["relationship_notes"] = notes
    return out


def _run(session, cypher: str, **params) -> List[dict]:
    q = Query(cypher, timeout=QUERY_TIMEOUT_SECONDS)
    return [r.data() for r in session.run(q, **params)]


def query_diabetes_graph(condition: str, query_type: str = "overview") -> Dict[str, Any]:
    """Read-only lookup in the diabetes knowledge graph.

    condition  : condition (or mechanism) name or alias, e.g. "type 1 diabetes",
                 "DKA", "prediabetes", "insulin resistance".
    query_type : "symptoms" | "risk_factors" | "screening_tests" | "overview".
    Returns a JSON-serializable dict; never raises.
    """
    # ---- input validation ----
    if not isinstance(condition, str) or not condition.strip():
        return _result("invalid_input", "condition must be a non-empty string.")
    if not isinstance(query_type, str) or query_type not in VALID_QUERY_TYPES:
        return _result("invalid_input",
                       f"query_type must be one of {list(VALID_QUERY_TYPES)}.")

    norm = _normalize(condition)
    if norm in AMBIGUOUS:
        return _result("ambiguous",
                       "'diabetes' is ambiguous. Ask the user which condition they mean.",
                       query_type=query_type, candidates=AMBIGUOUS[norm])
    name = ALIASES.get(norm, condition.strip())

    try:
        with read_session() as session:
            # ---- resolve the node ----
            found = _run(session, CYPHER_RESOLVE, n=name)
            if not found:
                candidates = [r["name"] for r in _run(session, CYPHER_ALL_NAMES)]
                return _result("not_found",
                               f"'{condition}' is not in the graph. Do not guess; choose one of "
                               "the candidates or use the vector search tool.",
                               query_type=query_type, candidates=candidates)
            cond = found[0]  # {node_id, name, description}

            # ---- run the fixed query ----
            rows = _run(session, CYPHER_BY_TYPE[query_type], condition_name=cond["name"])
    except Exception:
        # no stack trace / credentials in the message
        return _result("error", "The graph database is unavailable or the query failed.",
                       query_type=query_type)

    if not rows:
        return _result("no_data", f"'{cond['name']}' exists but the graph has no "
                       f"{query_type.replace('_', ' ')} relationships for it. "
                       "Use the vector search tool.", condition=cond, query_type=query_type)

    notes = {t: RELATIONSHIP_NOTES[t] for t in sorted({r["relationship"] for r in rows})
             if t in RELATIONSHIP_NOTES}
    unverified = sum(1 for r in rows if r.get("needs_verification"))
    msg = f"{len(rows)} item(s) found for {cond['name']}."
    if unverified:
        msg += (f" {unverified} item(s) have needs_verification=true: "
                "report them to the user as unverified.")
    return _result("ok", msg, condition=cond, query_type=query_type, results=rows, notes=notes)


if __name__ == "__main__":
    import json
    import sys
    cond = sys.argv[1] if len(sys.argv) > 1 else "type 1 diabetes"
    qt = sys.argv[2] if len(sys.argv) > 2 else "symptoms"
    print(json.dumps(query_diabetes_graph(cond, qt), indent=2))
