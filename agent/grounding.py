from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

_WORD = re.compile(r"[^\W_]+", re.UNICODE) 


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _WORD.findall(text or "")]


def stem(token: str) -> str:
    """Very light stemmer (plural / -ing / -ed). Deterministic and dependency free."""
    t = token.lower()
    if len(t) <= 3 or t.isdigit() or not t.isascii():
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith(("ss", "is", "us")):
        return t
    for suffix in ("ing", "ed", "es", "s"):
        if t.endswith(suffix) and len(t) - len(suffix) >= 4:
            return t[: -len(suffix)]
    return t


# Words that carry no topic information for a retrieval query.
GENERIC_TERMS: Set[str] = set(
    """
    diabetes diabetic diabetics mellitus type types what which who whom whose when where why how is are was were
    be been being do does did can could should would will may might must the a an and or of to in on for with by
    from at as about into between among over under than then that this these those there it its their them they
    you your me my i we our us tell explain describe list give show find provide please information info details
    detail detailed overview general generally common commonly usual usually typical main major basic brief simple
    relationship relationships relation related link linked links connection connected association associated
    compare comparison difference differences versus vs people person persons patient patients someone anyone
    experience experienced experiences according document documents database say says know known called use used
    using include including includes have has having get gets make makes also any all some more most many much very
    each other both only such same not no yes if so but around knowledge base graph neo4j chroma
    """.split()
)

# Words that can stand for each other in health text (all stems). Used only for matching.
_SYNONYM_GROUPS: List[Set[str]] = [
    {"symptom", "sign"},
    {"sugar", "glucose"},
    {"prevent", "prevention", "preventing", "prevents", "avoid"},
    {"diagnos", "diagnosis", "diagnostic", "diagnose", "criteria", "criterion", "test", "screen", "screening"},
    {"treat", "treatment", "therapy", "manage", "management"},
    {"cause", "caus", "reason", "etiology"},
    {"threshold", "cutoff", "criteria", "criterion", "level", "value", "range"},
    {"complication", "complicate", "outcome"},
    {"kidney", "renal", "nephropathy"},
    {"eye", "retinopathy", "retina", "vision"},
    {"nerve", "neuropathy"},
    {"heart", "cardiovascular", "cardiac"},
    {"exercise", "activity", "active", "physical"},
    {"diet", "nutrition", "food", "eating", "eat"},
    {"weight", "obesity", "overweight", "bmi"},
    {"pregnancy", "pregnant", "gestational"},
    {"resistance", "resistant"},
]
_SYNONYM_INDEX: Dict[str, Set[str]] = {}
for _group in _SYNONYM_GROUPS:
    for _w in _group:
        _SYNONYM_INDEX.setdefault(_w, set()).update(_group)


def _variants(stem_value: str) -> Set[str]:
    return {stem_value} | _SYNONYM_INDEX.get(stem_value, set())


def anchor_terms(query: str) -> List[str]:
    """Specific content terms of a query (stems), without generic words. Order preserved."""
    out: List[str] = []
    for tok in tokenize(query):
        if tok in GENERIC_TERMS or stem(tok) in GENERIC_TERMS:
            continue
        if tok.isdigit() and len(tok) < 2:  # "type 2": a single digit is noise
            continue
        s = stem(tok)
        if s not in out:
            out.append(s)
    return out


def _text_stems(text: str) -> Set[str]:
    toks = tokenize(text)
    return {stem(t) for t in toks} | set(toks)


def matched_anchors(text: str, anchors: Sequence[str]) -> List[str]:
    """Which anchor terms (or their synonyms) occur in ``text``."""
    have = _text_stems(text)
    return [a for a in anchors if _variants(a) & have]


def min_term_coverage() -> float:
    """Share of the query's specific terms that the retrieved set must mention (env: AGENT_RAG_MIN_TERM_COVERAGE)."""
    try:
        return float(os.getenv("AGENT_RAG_MIN_TERM_COVERAGE", "0.4"))
    except ValueError:
        return 0.4


def assess_relevance(texts: Sequence[str], query: str, min_coverage: Optional[float] = None) -> Dict[str, Any]:
    """Result-set relevance check.

    Returns {"anchors", "per_passage", "unmatched", "coverage", "relevant"}.
    The set is *not relevant* when the query has specific terms and the passages together mention fewer
    than ``min_coverage`` of them. Queries made only of generic words are never gated.
    """
    threshold = min_term_coverage() if min_coverage is None else min_coverage
    anchors = anchor_terms(query)
    per_passage = [matched_anchors(t, anchors) for t in texts]
    union: List[str] = []
    for m in per_passage:
        for a in m:
            if a not in union:
                union.append(a)
    unmatched = [a for a in anchors if a not in union]
    coverage = (len(union) / len(anchors)) if anchors else 1.0
    relevant = (not anchors) or threshold <= 0 or coverage >= threshold
    return {
        "anchors": anchors,
        "per_passage": per_passage,
        "unmatched": unmatched,
        "coverage": round(coverage, 3),
        "relevant": bool(relevant),
    }


def query_signature(query: str) -> frozenset:
    """Order-free signature of a query (anchors + generic content), used to spot duplicate searches."""
    return frozenset(stem(t) for t in tokenize(query) if t not in GENERIC_TERMS) or frozenset(
        stem(t) for t in tokenize(query)
    )


def similar_queries(a: str, b: str, threshold: float = 0.75) -> bool:
    sa, sb = query_signature(a), query_signature(b)
    if not sa or not sb:
        return a.strip().lower() == b.strip().lower()
    return len(sa & sb) / len(sa | sb) >= threshold


# --------------------------------------------------------------------------- organizations
# Identified ONLY from a document / source NAME. Never from the passage text, never from memory.
# Acronyms are matched case-SENSITIVELY ("WHO", not "who"), full names case-insensitively, so a file such as
# "who_gets_diabetes.pdf" is NOT labelled WHO by accident. If your files use other names, list the VERIFIED
# organization of each file here (lower-case file name -> organization); this map always wins.
SOURCE_ORGANIZATIONS: Dict[str, str] = {
    # "my_who_file.pdf": "WHO",
}

_ACR = r"(?<![A-Za-z0-9]){}(?![A-Za-z0-9])"
_ORG_NAME_RE = [
    ("WHO", re.compile(_ACR.format("WHO") + r"|(?i:world[\s_\-]*health[\s_\-]*organi[sz]ation)")),
    ("CDC", re.compile(_ACR.format("CDC") + r"|(?i:centers?[\s_\-]*for[\s_\-]*disease[\s_\-]*control)")),
    ("ADA", re.compile(_ACR.format("ADA") + r"|(?i:american[\s_\-]*diabetes[\s_\-]*association)")),
    ("NIDDK", re.compile(r"NIDDK|(?i:national[\s_\-]*institute[\s_\-]*of[\s_\-]*diabetes)")),
    ("NIH", re.compile(_ACR.format("NIH") + r"|(?i:national[\s_\-]*institutes?[\s_\-]*of[\s_\-]*health)")),
    ("IDF", re.compile(_ACR.format("IDF") + r"|(?i:international[\s_\-]*diabetes[\s_\-]*federation)")),
    ("NHS", re.compile(_ACR.format("NHS"))),
]

# Organization mentions in free text (user question / LLM answer). Acronyms are case-SENSITIVE here,
# because "who" and "ada" are ordinary words.
_ORG_TEXT_RE = [
    ("WHO", re.compile(r"\bWHO\b|World Health Organi[sz]ation|منظمة الصحة العالمية")),
    ("CDC", re.compile(r"\bCDC\b|Centers? for Disease Control|مراكز السيطرة على الأمراض")),
    ("ADA", re.compile(r"\bADA\b|American Diabetes Association|الجمعية الأمريكية للسكري")),
    ("NIDDK", re.compile(r"\bNIDDK\b|National Institute of Diabetes and Digestive")),
    ("NIH", re.compile(r"\bNIH\b|National Institutes? of Health")),
    ("IDF", re.compile(r"\bIDF\b|International Diabetes Federation|الاتحاد الدولي للسكري")),
    ("NHS", re.compile(r"\bNHS\b")),
]


def organization_from_source(source_name: Optional[str]) -> Optional[str]:
    """Organization identifiable from a document NAME, else None. Never guesses."""
    name = str(source_name or "")
    mapped = SOURCE_ORGANIZATIONS.get(name.strip().lower())
    if mapped:
        return mapped
    for org, rx in _ORG_NAME_RE:
        if rx.search(name):
            return org
    return None


def organizations_in_text(text: str) -> List[str]:
    """Organizations explicitly named in free text (case-sensitive acronyms)."""
    found: List[str] = []
    for org, rx in _ORG_TEXT_RE:
        if rx.search(text or "") and org not in found:
            found.append(org)
    return found


# --------------------------------------------------------------------------- conditions
_CONDITION_TEXT_RE = [
    ("type 1 diabetes", re.compile(r"type\s*(?:1|i|one)\b|\bt1d(?:m)?\b|النوع\s*(?:الاول|الأول|1)", re.IGNORECASE)),
    ("type 2 diabetes", re.compile(r"type\s*(?:2|ii|two)\b|\bt2d(?:m)?\b|النوع\s*(?:الثاني|2)", re.IGNORECASE)),
    ("gestational diabetes", re.compile(r"gestational|\bgdm\b|سكري\s*الحمل", re.IGNORECASE)),
    ("prediabetes", re.compile(r"pre[\s\-]?diabet|ما\s*قبل\s*السكري", re.IGNORECASE)),
]


def conditions_in_text(text: str) -> List[str]:
    """Canonical conditions named in free text."""
    return [name for name, rx in _CONDITION_TEXT_RE if rx.search(text or "")]


def canonical_condition(name: Optional[str]) -> Optional[str]:
    found = conditions_in_text(name or "")
    return found[0] if len(found) == 1 else None


# --------------------------------------------------------------------------- evidence
def _locator_text(locator: Any) -> str:
    return str(locator).strip() if locator not in (None, "") else ""


def build_evidence(results: Sequence[dict]) -> List[Dict[str, Any]]:
    """Flatten tool result envelopes into citable evidence items with stable ids (D#, G#, M#)."""
    evidence: List[Dict[str, Any]] = []
    seen: Set[Tuple] = set()
    d = g = m = 0
    for r in results or []:
        if not r.get("ok"):
            continue
        tool = r.get("tool")
        data = r.get("data") or {}
        if tool == "search_health_documents":
            for p in data.get("passages") or []:
                key = ("D", p.get("source"), p.get("locator"), str(p.get("text", ""))[:80])
                if key in seen:
                    continue
                seen.add(key)
                d += 1
                evidence.append(
                    {
                        "id": f"D{d}",
                        "type": "document_passage",
                        "source": p.get("source"),
                        "page": _locator_text(p.get("locator")),
                        "organization": organization_from_source(p.get("source")),
                        "text": p.get("text"),
                        "matched_query_terms": p.get("matched_terms", []),
                    }
                )
        elif tool == "query_diabetes_graph":
            for rel in data.get("relationships") or []:
                key = ("G", rel.get("source"), rel.get("relation"), rel.get("target"), rel.get("source_document"))
                if key in seen:
                    continue
                seen.add(key)
                g += 1
                page = rel.get("source_page")
                item = {
                    "id": f"G{g}",
                    "type": "graph_relationship",
                    "statement": f"{rel.get('source')} -[{rel.get('relation')}]-> {rel.get('target')}",
                    "source_document": rel.get("source_document"),
                    "page": f"page {page}" if page not in (None, "") else "",
                    "organization": organization_from_source(rel.get("source_document")),
                    "supporting_evidence": rel.get("supporting_evidence"),
                    "needs_verification": rel.get("needs_verification"),
                }
                if "matches_related_to" in rel:
                    item["matches_related_to"] = rel["matches_related_to"]
                evidence.append(item)
        elif tool == "predict_diabetes_risk" and data.get("status") == "ok":
            m += 1
            evidence.append({"id": f"M{m}", "type": "ml_model_result", "result": data})
    return evidence


def _source_key(item: Dict[str, Any]) -> Tuple:
    if item["type"] == "document_passage":
        return ("doc", item.get("source"), item.get("page"))
    if item["type"] == "graph_relationship":
        return ("graph", item.get("source_document"), item.get("page"))
    return ("ml", str((item.get("result") or {}).get("model_version")))


def _source_label(item: Dict[str, Any]) -> str:
    if item["type"] == "document_passage":
        label = str(item.get("source") or "unknown document")
        return label + (f" ({item['page']})" if item.get("page") else "")
    if item["type"] == "graph_relationship":
        doc = item.get("source_document")
        if not doc:
            return "Knowledge graph (no source document recorded)"
        return f"Knowledge graph - {doc}" + (f" ({item['page']})" if item.get("page") else "")
    version = (item.get("result") or {}).get("model_version")
    return "ML risk model" + (f" (version {version})" if version else "")


_MARKER_GROUP = re.compile(r"\[\s*([DGM]\d+(?:\s*[,;]\s*[DGM]\d+)*)\s*\]")
_ID = re.compile(r"[DGM]\d+")


def render_citations(answer: str, evidence: Sequence[Dict[str, Any]]) -> Tuple[str, List[str]]:
    """Replace [D1]/[G2, D3] markers by numbered references [1] and return the numbered source lines.

    Unknown ids are dropped. Evidence items that come from the same document page share one number.
    Returns (text, source_lines). Only evidence that was actually cited appears in the lines.
    """
    by_id = {e["id"]: e for e in evidence}
    number_of: Dict[Tuple, int] = {}
    lines: List[str] = []

    def number(item: Dict[str, Any]) -> int:
        key = _source_key(item)
        if key not in number_of:
            number_of[key] = len(number_of) + 1
            lines.append(f"[{number_of[key]}] {_source_label(item)}")
        return number_of[key]

    def repl(match: "re.Match") -> str:
        nums: List[int] = []
        for ident in _ID.findall(match.group(1)):
            item = by_id.get(ident)
            if item is not None:
                n = number(item)
                if n not in nums:
                    nums.append(n)
        return ("[" + ", ".join(str(n) for n in nums) + "]") if nums else ""

    text = _MARKER_GROUP.sub(repl, answer or "")
    text = re.sub(r"[ \t]+([.,;:!?])", r"\1", text)  # tidy a space left before punctuation
    return text, lines


def cited_organizations(text: str, evidence: Sequence[Dict[str, Any]], cited_ids: Iterable[str]) -> Set[str]:
    by_id = {e["id"]: e for e in evidence}
    return {by_id[i]["organization"] for i in cited_ids if i in by_id and by_id[i].get("organization")}


def ids_in_text(answer: str) -> List[str]:
    out: List[str] = []
    for group in _MARKER_GROUP.findall(answer or ""):
        for ident in _ID.findall(group):
            if ident not in out:
                out.append(ident)
    return out


def retrieved_source_lines(evidence: Sequence[Dict[str, Any]]) -> List[str]:
    """Unique source labels of ALL retrieved evidence (used only when citations are unavailable)."""
    seen: Set[Tuple] = set()
    lines: List[str] = []
    for e in evidence:
        if e["type"] == "ml_model_result":
            continue
        key = _source_key(e)
        if key not in seen:
            seen.add(key)
            lines.append(f"- {_source_label(e)}")
    return lines


# --------------------------------------------------------------------------- LLM final-answer JSON
def parse_final_json(text: str) -> Optional[Dict[str, Any]]:
    """Parse the final LLM reply ({"answer": str, "unanswered_parts": [str]}). None if unusable."""
    if not text:
        return None
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE)
    candidates = [cleaned]
    first, last = cleaned.find("{"), cleaned.rfind("}")
    if first != -1 and last > first:
        candidates.append(cleaned[first : last + 1])
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("answer"), str):
            parts = obj.get("unanswered_parts")
            obj["unanswered_parts"] = [str(p).strip() for p in parts if str(p).strip()] if isinstance(parts, list) else []
            return obj
    return None


# --------------------------------------------------------------------------- retrieval notes
def retrieval_notes(
    results: Sequence[dict],
    call_history: Sequence[Dict[str, Any]],
    user_text: str,
    evidence: Sequence[Dict[str, Any]],
) -> List[str]:
    """Gaps computed from tool results (never from the LLM). Shown to the user and given to the final LLM."""
    notes: List[str] = []
    graph_entities_queried: Set[str] = set()
    graph_used = False
    for r in results or []:
        tool, ok, data = r.get("tool"), r.get("ok"), r.get("data") or {}
        if not ok:
            err = r.get("error") or {}
            notes.append(f"{tool} was unavailable ({err.get('code')}): its information could not be used.")
            continue
        if tool == "search_health_documents":
            if not data.get("passages"):
                q = data.get("query")
                notes.append(
                    "Document search found no relevant passages"
                    + (f" for \"{q}\"" if q else "")
                    + (
                        f" (the retrieved text did not mention: {', '.join(data.get('unmatched_query_terms') or [])})"
                        if data.get("unmatched_query_terms")
                        else ""
                    )
                    + "."
                )
        elif tool == "query_diabetes_graph":
            graph_used = True
            entity = data.get("entity") or "the requested condition"
            canon = canonical_condition(entity)
            if canon:
                graph_entities_queried.add(canon)
            status = data.get("status")
            qtype = data.get("query_type") or "overview"
            if status in ("no_data", "not_found"):
                notes.append(f"Knowledge graph: no {qtype.replace('_', ' ')} relationships found for {entity} ({status}).")
            elif status == "ambiguous":
                notes.append(f"Knowledge graph: '{entity}' was ambiguous, so no relationships were returned.")
            if data.get("related_to") and status == "ok" and not data.get("related_matches"):
                notes.append(
                    f"Knowledge graph: no relationship between {entity} and \"{data.get('related_to')}\" was found."
                )
        elif tool == "predict_diabetes_risk":
            status = data.get("status")
            if status == "unavailable":
                notes.append("Personal risk prediction is not currently available (the ML model is not ready).")
            elif status == "missing_inputs":
                notes.append("Personal risk prediction needs more input values; none was produced.")
    # Organizations the user asked about that have no identifiable evidence.
    requested = organizations_in_text(user_text)
    available = {e.get("organization") for e in evidence if e.get("organization")}
    for org in requested:
        if org not in available:
            notes.append(
                f"No retrieved document is identifiable as coming from {org} (organizations are identified from "
                "document names only), so nothing is attributed to it."
            )

    # Conditions the agent actually asked the graph about (requested names count, not only resolved ones).
    for h in call_history or []:
        if h.get("name") == "query_diabetes_graph" and (h.get("envelope") or {}).get("ok"):
            canon = canonical_condition((h.get("args") or {}).get("condition"))
            if canon:
                graph_entities_queried.add(canon)

    # Graph asked about several conditions but only some were queried.
    if graph_used:
        wanted = conditions_in_text(user_text)
        missing = [c for c in wanted if c not in graph_entities_queried]
        if len(wanted) > 1 and missing:
            notes.append(
                "Knowledge graph was not queried for: " + ", ".join(missing) + ". Graph results above are partial."
            )
    # de-duplicate, keep order
    out: List[str] = []
    for n in notes:
        if n not in out:
            out.append(n)
    return out
