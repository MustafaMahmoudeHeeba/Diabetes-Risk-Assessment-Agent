"""Offline tests for query_diabetes_graph(): the Neo4j session is replaced by a fake,
so these check the tool's own logic (validation, aliases, statuses, error handling)."""
import json
import re

import pytest

from knowledge_graph import queries
from knowledge_graph.queries import query_diabetes_graph

CONDITIONS = [
    {"node_id": "C01", "name": "Type 1 diabetes"},
    {"node_id": "C02", "name": "Type 2 diabetes"},
    {"node_id": "C06", "name": "Hypoglycemia"},
    {"node_id": "C05", "name": "Diabetic ketoacidosis (DKA)"},
]


class _Rec:
    def __init__(self, d):
        self._d = d

    def data(self):
        return self._d


class FakeSession:
    """Answers the three kinds of Cypher the tool sends; records every call."""

    def __init__(self, rows=None, fail=None):
        self.rows, self.fail, self.calls = rows or [], fail, []

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run(self, query, **params):
        if self.fail:
            raise self.fail
        text = getattr(query, "text", query)
        self.calls.append((text, params))
        if "$n" in text:                              # resolve the condition
            hit = [c for c in CONDITIONS if c["name"].lower() == params["n"].lower()]
            return [_Rec(c) for c in hit]
        if "ORDER BY c.node_id" in text and "$condition_name" not in text:  # all conditions
            return [_Rec(c) for c in CONDITIONS]
        return [_Rec(r) for r in self.rows]           # relationship query


def _row(**kw):
    base = dict(condition="Type 1 diabetes", node_id="S01", name="Increased thirst",
                source_document="NIDDK_Type1", source_page="1",
                supporting_evidence="x", needs_verification=False)
    base.update(kw)
    return base


@pytest.fixture
def use_session(monkeypatch):
    def _install(session):
        monkeypatch.setattr(queries, "read_session", lambda: session)
        return session
    return _install


@pytest.fixture(autouse=True)
def _no_real_db(monkeypatch):
    def boom():
        raise AssertionError("a real DB session was opened in an offline test")
    monkeypatch.setattr(queries, "read_session", boom)


# ---------- input validation (must not touch the DB) ----------
@pytest.mark.parametrize("bad", ["", "   ", None, 123, [], {}, 4.5])
def test_invalid_condition(bad):
    r = query_diabetes_graph(bad, "symptoms")
    assert r["status"] == "invalid_input" and r["results"] == [] and r["count"] == 0


@pytest.mark.parametrize("bad", ["cures", "", None, 5, "SYMPTOMS", ["symptoms"]])
def test_invalid_query_type(bad):
    r = query_diabetes_graph("Type 1 diabetes", bad)
    assert r["status"] == "invalid_input"
    assert "symptoms" in r["message"]


@pytest.mark.parametrize("text", ["diabetes", "  Diabetes ", "DIABETES"])
def test_ambiguous_diabetes_returns_candidates_without_db(text):
    r = query_diabetes_graph(text, "symptoms")
    assert r["status"] == "ambiguous"
    assert r["candidates"] == ["Type 1 diabetes", "Type 2 diabetes", "Prediabetes"]


# ---------- aliases ----------
@pytest.mark.parametrize("given,resolved", [
    ("DKA", "Diabetic ketoacidosis (DKA)"),
    ("low blood sugar", "Hypoglycemia"),
    ("  Low   Blood   Sugar ", "Hypoglycemia"),
    ("t1d", "Type 1 diabetes"),
    ("TYPE 2", "Type 2 diabetes"),
])
def test_alias_and_case_resolution(use_session, given, resolved):
    s = use_session(FakeSession(rows=[_row()]))
    r = query_diabetes_graph(given, "symptoms")
    assert r["status"] == "ok"
    assert r["condition"]["name"] == resolved
    assert s.calls[0][1]["n"] == resolved


def test_non_alias_name_is_matched_case_insensitively(use_session):
    s = use_session(FakeSession(rows=[_row()]))
    r = query_diabetes_graph("type 1 DIABETES", "symptoms")
    assert r["status"] == "ok" and r["condition"]["name"] == "Type 1 diabetes"
    assert s.calls[0][1]["n"] == "type 1 DIABETES"   # DB does the toLower() comparison


# ---------- statuses ----------
def test_ok_result_shape_and_json_serializable(use_session):
    use_session(FakeSession(rows=[_row(), _row(node_id="S02", name="Frequent urination")]))
    r = query_diabetes_graph("Type 1 diabetes", "symptoms")
    assert r["status"] == "ok" and r["count"] == 2 == len(r["results"])
    assert r["query_type"] == "symptoms"
    assert r["condition"] == {"node_id": "C01", "name": "Type 1 diabetes"}
    for item in r["results"]:
        assert item["relationship"] == "HAS_SYMPTOM" and item["label"] == "Symptom"
        assert item["direction"] == "outgoing" and "condition" not in item
        assert item["source_document"] and item["source_page"]
    json.dumps(r)  # must not raise


@pytest.mark.parametrize("qt,rel,label", [
    ("symptoms", "HAS_SYMPTOM", "Symptom"),
    ("risk_factors", "HAS_RISK_FACTOR", "RiskFactor"),
    ("screening_tests", "TESTED_BY", "ScreeningTest"),
])
def test_each_query_type_uses_its_relationship(use_session, qt, rel, label):
    s = use_session(FakeSession(rows=[_row()]))
    r = query_diabetes_graph("Type 2 diabetes", qt)
    assert r["results"][0]["relationship"] == rel and r["results"][0]["label"] == label
    assert rel in s.calls[-1][0]


def test_overview_keeps_relationship_info_from_db(use_session):
    row = _row(relationship="CAN_LEAD_TO", direction="incoming", label="Condition")
    use_session(FakeSession(rows=[row]))
    r = query_diabetes_graph("Type 2 diabetes", "overview")
    assert r["results"][0]["relationship"] == "CAN_LEAD_TO"
    assert r["results"][0]["direction"] == "incoming"
    assert "condition" not in r["results"][0]


def test_unverified_items_are_flagged_in_message(use_session):
    use_session(FakeSession(rows=[_row(needs_verification=True), _row(node_id="S02")]))
    r = query_diabetes_graph("Type 1 diabetes", "symptoms")
    assert r["status"] == "ok" and "needs_verification" in r["message"] and "1 item" in r["message"]


def test_no_data_when_condition_exists_but_has_no_rows(use_session):
    use_session(FakeSession(rows=[]))
    r = query_diabetes_graph("Hypoglycemia", "risk_factors")
    assert r["status"] == "no_data" and r["condition"]["name"] == "Hypoglycemia"
    assert "vector search" in r["message"]


def test_not_found_lists_candidates_and_says_do_not_guess(use_session):
    use_session(FakeSession())
    r = query_diabetes_graph("Gestational diabetes", "symptoms")
    assert r["status"] == "not_found" and r["results"] == []
    assert r["candidates"] == [c["name"] for c in CONDITIONS]
    assert "not guess" in r["message"].lower()


# ---------- robustness ----------
@pytest.mark.parametrize("exc", [RuntimeError("password=SECRET123 bolt://x"), ConnectionError("down"),
                                 TimeoutError("slow"), ValueError("weird")])
def test_db_failure_returns_error_without_leaking_details(use_session, exc):
    use_session(FakeSession(fail=exc))
    r = query_diabetes_graph("Type 1 diabetes", "symptoms")  # must not raise
    assert r["status"] == "error" and r["results"] == []
    assert "SECRET123" not in json.dumps(r) and "bolt://" not in json.dumps(r)


def test_cypher_injection_text_is_only_ever_a_parameter(use_session):
    s = use_session(FakeSession())
    evil = "x' }) DETACH DELETE (n) //"
    r = query_diabetes_graph(evil, "overview")
    assert r["status"] == "not_found"
    for text, params in s.calls:
        assert evil not in text
    assert s.calls[0][1]["n"] == evil


def test_all_fixed_cypher_is_read_only_and_parameterized():
    statements = [c[0] for c in queries.CYPHER_BY_TYPE.values()]
    statements += [queries.CYPHER_OVERVIEW, queries.CYPHER_ALL_CONDITIONS]
    forbidden = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|LOAD CSV|CALL)\b", re.I)
    for st in statements:
        assert not forbidden.search(st), st
        assert "LIMIT" in st or st is queries.CYPHER_ALL_CONDITIONS


def test_results_are_capped_and_queries_have_timeout(use_session):
    assert queries.MAX_RESULTS == 50 and queries.QUERY_TIMEOUT_SECONDS == 10
    assert f"LIMIT {queries.MAX_RESULTS}" in queries.CYPHER_OVERVIEW
    q = None

    class Spy(FakeSession):
        def run(self, query, **p):
            nonlocal q
            q = query
            return super().run(query, **p)

    use_session(Spy(rows=[_row()]))
    query_diabetes_graph("Type 1 diabetes", "symptoms")
    assert getattr(q, "timeout", None) == queries.QUERY_TIMEOUT_SECONDS


def test_tool_never_raises_for_any_input_combo():
    for c in ["", None, 0, "diabetes", "x" * 10_000, "😀", "\n\t"]:
        for t in ["overview", "bad", None, 1]:
            out = query_diabetes_graph(c, t)
            assert out["status"] in {"invalid_input", "ambiguous", "error", "not_found", "ok", "no_data"}
