"""Knowledge-graph query tool (independent of LangGraph / Ollama).

query_diabetes_graph() follows section 6 of
neo4j/data/Neo4j_Implementation_Specification.pdf: read-only, fixed
parameterized Cypher only, JSON-serializable result, never raises.
"""
import re
from typing import Any, Dict, List, Optional

from neo4j import Query

from knowledge_graph.connection import read_session

QUERY_TIMEOUT_SECONDS = 10
MAX_RESULTS = 50

# ---- fixed Cypher (spec 5.4 - 5.7). Never build Cypher from LLM text. ----
_RETURN_FIELDS = (
    "RETURN c.name AS condition, {alias}.node_id AS node_id, {alias}.name AS name, "
    "r.source_document AS source_document, r.source_page AS source_page, "
    "r.supporting_evidence AS supporting_evidence, r.needs_verification AS needs_verification "
)

CYPHER_BY_TYPE = {
    "symptoms": (
        "MATCH (c:Condition) WHERE toLower(c.name) = toLower($condition_name) "
        "MATCH (c)-[r:HAS_SYMPTOM]->(x:Symptom) "
        + _RETURN_FIELDS.format(alias="x") + f"ORDER BY x.node_id LIMIT {MAX_RESULTS}",
        "HAS_SYMPTOM", "Symptom",
    ),
    "risk_factors": (
        "MATCH (c:Condition) WHERE toLower(c.name) = toLower($condition_name) "
        "MATCH (c)-[r:HAS_RISK_FACTOR]->(x:RiskFactor) "
        + _RETURN_FIELDS.format(alias="x") + f"ORDER BY x.node_id LIMIT {MAX_RESULTS}",
        "HAS_RISK_FACTOR", "RiskFactor",
    ),
    "screening_tests": (
        "MATCH (c:Condition) WHERE toLower(c.name) = toLower($condition_name) "
        "MATCH (c)-[r:TESTED_BY]->(x:ScreeningTest) "
        + _RETURN_FIELDS.format(alias="x") + f"ORDER BY x.node_id LIMIT {MAX_RESULTS}",
        "TESTED_BY", "ScreeningTest",
    ),
}

CYPHER_OVERVIEW = (
    "MATCH (c:Condition) WHERE toLower(c.name) = toLower($condition_name) "
    "MATCH (c)-[r]-(n) "
    "RETURN c.name AS condition, type(r) AS relationship, "
    "CASE WHEN startNode(r) = c THEN 'outgoing' ELSE 'incoming' END AS direction, "
    "labels(n)[0] AS label, n.node_id AS node_id, n.name AS name, "
    "r.source_document AS source_document, r.source_page AS source_page, "
    "r.supporting_evidence AS supporting_evidence, r.needs_verification AS needs_verification "
    f"ORDER BY relationship, direction, node_id LIMIT {MAX_RESULTS}"
)

CYPHER_ALL_CONDITIONS = (
    "MATCH (c:Condition) RETURN c.node_id AS node_id, c.name AS name ORDER BY c.node_id"
)

VALID_QUERY_TYPES = ("symptoms", "risk_factors", "screening_tests", "overview")

# normalized input -> exact Condition name in the graph (spec 6.2)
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
}
AMBIGUOUS = {"diabetes": ["Type 1 diabetes", "Type 2 diabetes", "Prediabetes"]}


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _result(status: str, message: str, condition=None, query_type=None,
            results: Optional[List[dict]] = None, candidates: Optional[List[str]] = None) -> Dict[str, Any]:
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
    return out


def _run(session, cypher: str, **params) -> List[dict]:
    q = Query(cypher, timeout=QUERY_TIMEOUT_SECONDS)
    return [r.data() for r in session.run(q, **params)]


def query_diabetes_graph(condition: str, query_type: str = "overview") -> Dict[str, Any]:
    """Read-only lookup in the diabetes knowledge graph.

    condition  : condition name or alias, e.g. "type 1 diabetes", "DKA", "prediabetes".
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
            # ---- resolve the condition ----
            found = _run(
                session,
                "MATCH (c:Condition) WHERE toLower(c.name) = toLower($n) "
                "RETURN c.node_id AS node_id, c.name AS name",
                n=name,
            )
            if not found:
                candidates = [r["name"] for r in _run(session, CYPHER_ALL_CONDITIONS)]
                return _result("not_found",
                               f"Condition '{condition}' is not in the graph. "
                               "Do not guess; choose one of the candidates or use the vector search tool.",
                               query_type=query_type, candidates=candidates)
            resolved = found[0]
            cond = {"node_id": resolved["node_id"], "name": resolved["name"]}

            # ---- run the fixed query ----
            if query_type == "overview":
                rows = _run(session, CYPHER_OVERVIEW, condition_name=resolved["name"])
                rows = [{k: v for k, v in r.items() if k != "condition"} for r in rows]
            else:
                cypher, rel, label = CYPHER_BY_TYPE[query_type]
                raw = _run(session, cypher, condition_name=resolved["name"])
                rows = [
                    {"relationship": rel, "direction": "outgoing", "label": label,
                     **{k: v for k, v in r.items() if k != "condition"}}
                    for r in raw
                ]
    except Exception:
        # no stack trace / credentials in the message (spec 7.1)
        return _result("error", "The graph database is unavailable or the query failed.",
                       query_type=query_type)

    if not rows:
        return _result("no_data", "Condition exists but the graph has no "
                       f"{query_type.replace('_', ' ')} relationships for it. "
                       "Use the vector search tool.", condition=cond, query_type=query_type)

    unverified = sum(1 for r in rows if r.get("needs_verification"))
    msg = f"{len(rows)} item(s) found for {cond['name']}."
    if unverified:
        msg += f" {unverified} item(s) have needs_verification=true: report them to the user as unverified."
    return _result("ok", msg, condition=cond, query_type=query_type, results=rows)


if __name__ == "__main__":
    import json
    import sys
    cond = sys.argv[1] if len(sys.argv) > 1 else "type 1 diabetes"
    qt = sys.argv[2] if len(sys.argv) > 2 else "symptoms"
    print(json.dumps(query_diabetes_graph(cond, qt), indent=2))
