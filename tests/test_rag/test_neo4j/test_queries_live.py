"""Live tests: need a running Neo4j with the graph imported (python -m knowledge_graph.populate).
Skipped automatically when the DB is not reachable. Ground truth is computed from the CSV files."""
import json

import pytest

from knowledge_graph import populate, schema
from knowledge_graph.connection import read_session, write_session
from knowledge_graph.queries import query_diabetes_graph

pytestmark = pytest.mark.usefixtures("live_db")

REL_FOR = {"symptoms": "HAS_SYMPTOM", "risk_factors": "HAS_RISK_FACTOR",
           "screening_tests": "TESTED_BY"}


def _expected_ids(cond_id, rel_type, rels):
    return sorted(r["target_id"] for r in rels
                  if r["source_id"] == cond_id and r["relationship"] == rel_type)


# ---------- graph content ----------
def test_node_counts_in_db_match_spec():
    with read_session() as s:
        got = {r["l"]: r["n"] for r in s.run("MATCH (n) RETURN labels(n)[0] AS l, count(*) AS n")}
    assert got == schema.EXPECTED_NODE_COUNTS


def test_relationship_counts_in_db_match_spec():
    with read_session() as s:
        got = {r["t"]: r["n"] for r in s.run("MATCH ()-[r]->() RETURN type(r) AS t, count(*) AS n")}
    assert got == schema.EXPECTED_REL_COUNTS


def test_no_isolated_nodes_and_full_provenance_in_db():
    with read_session() as s:
        iso = s.run("MATCH (n) WHERE NOT (n)--() RETURN count(n) AS c").single()["c"]
        bad = s.run("MATCH ()-[r]->() WHERE r.source_document IS NULL OR r.source_page IS NULL "
                    "OR r.supporting_evidence IS NULL RETURN count(r) AS c").single()["c"]
    assert iso == 0 and bad == 0


def test_uniqueness_constraints_exist():
    with read_session() as s:
        names = {r["name"] for r in s.run("SHOW CONSTRAINTS")}
    for label in schema.LABEL_PREFIX:
        assert f"{label.lower()}_id" in names


def test_needs_verification_flag_matches_csv(rels):
    expected = sum(r["supporting_evidence"].startswith("[VERIFY]") for r in rels)
    with read_session() as s:
        got = s.run("MATCH ()-[r]->() WHERE r.needs_verification = true RETURN count(r) AS c").single()["c"]
    assert got == expected


def test_read_session_cannot_write():
    with pytest.raises(Exception):
        with read_session() as s:
            s.run("CREATE (:Condition {node_id: 'C99', name: 'should not exist'})").consume()
    with read_session() as s:
        assert s.run("MATCH (n {node_id:'C99'}) RETURN count(n) AS c").single()["c"] == 0


def test_duplicate_node_id_is_blocked_by_constraint():
    with pytest.raises(Exception):
        with write_session() as s:
            s.run("CREATE (:Condition {node_id: 'C01', name: 'duplicate of C01'})").consume()


def test_populate_is_idempotent(nodes, rels):
    populate.import_nodes(nodes)
    populate.import_relationships(rels)
    assert populate.verify_counts() is True


# ---------- the tool against the real graph ----------
def test_every_condition_and_query_type_matches_csv(conditions, rels):
    """15 conditions x 3 query types: the DB answer equals what the CSV says."""
    for c in conditions:
        for qt, rel in REL_FOR.items():
            r = query_diabetes_graph(c["name"], qt)
            exp = _expected_ids(c["node_id"], rel, rels)
            if exp:
                assert r["status"] == "ok", (c["name"], qt, r)
                assert sorted(x["node_id"] for x in r["results"]) == exp, (c["name"], qt)
            else:
                assert r["status"] == "no_data", (c["name"], qt, r)


def test_overview_covers_incoming_and_outgoing_edges(rels):
    r = query_diabetes_graph("Type 2 diabetes", "overview")
    assert r["status"] == "ok"
    assert {x["direction"] for x in r["results"]} == {"incoming", "outgoing"}
    expected = sum(1 for x in rels if "C02" in (x["source_id"], x["target_id"]))
    assert r["count"] == expected


@pytest.mark.parametrize("alias,name", [
    ("DKA", "Diabetic ketoacidosis (DKA)"), ("low blood sugar", "Hypoglycemia"),
    ("T1D", "Type 1 diabetes"), ("type 2", "Type 2 diabetes"),
    ("pre-diabetes", "Prediabetes"), ("LADA", "Latent autoimmune diabetes in adults (LADA)"),
])
def test_aliases_resolve_in_real_graph(alias, name):
    r = query_diabetes_graph(alias, "overview")
    assert r["status"] == "ok" and r["condition"]["name"] == name


def test_case_insensitive_condition_name():
    a = query_diabetes_graph("PREDIABETES", "symptoms")
    b = query_diabetes_graph("prediabetes", "symptoms")
    assert a == b


def test_results_always_carry_provenance():
    r = query_diabetes_graph("Type 1 diabetes", "overview")
    for item in r["results"]:
        assert item["source_document"] in populate.ALLOWED_DOCS
        assert item["source_page"] and item["supporting_evidence"]


def test_not_found_returns_all_15_candidates(conditions):
    r = query_diabetes_graph("Gestational diabetes", "symptoms")
    assert r["status"] == "not_found"
    assert sorted(r["candidates"]) == sorted(c["name"] for c in conditions)


def test_ambiguous_diabetes_in_real_run():
    assert query_diabetes_graph("diabetes", "overview")["status"] == "ambiguous"


def test_injection_attempt_is_harmless_and_graph_is_intact():
    r = query_diabetes_graph("x' }) DETACH DELETE (n) //", "overview")
    assert r["status"] == "not_found"
    with read_session() as s:
        assert s.run("MATCH (n) RETURN count(n) AS c").single()["c"] == 44


def test_all_outputs_are_json_serializable(conditions):
    for c in conditions:
        for qt in ("symptoms", "risk_factors", "screening_tests", "overview"):
            json.dumps(query_diabetes_graph(c["name"], qt))
