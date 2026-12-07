"""Offline tests: the CSV files and the validation rules in populate.py / schema.py."""
import copy
from collections import Counter

import pytest

from knowledge_graph import populate, schema


# ---------- the real data files ----------
def test_real_csv_files_pass_validation(nodes, rels):
    populate.validate(nodes, rels)  # raises ValueError on any data error


def test_node_counts_match_spec(nodes):
    assert dict(Counter(n["label"] for n in nodes)) == schema.EXPECTED_NODE_COUNTS
    assert len(nodes) == 44


def test_relationship_counts_match_spec(rels):
    assert dict(Counter(r["relationship"] for r in rels)) == schema.EXPECTED_REL_COUNTS
    assert len(rels) == 44


def test_no_isolated_nodes(nodes, rels):
    used = {r["source_id"] for r in rels} | {r["target_id"] for r in rels}
    assert [n["node_id"] for n in nodes if n["node_id"] not in used] == []


def test_every_relationship_has_provenance(rels):
    for r in rels:
        assert r["source_document"] in populate.ALLOWED_DOCS
        assert r["source_page"].strip()
        assert r["supporting_evidence"].strip()


def test_constraints_cover_every_label():
    assert len(schema.CONSTRAINTS) == len(schema.LABEL_PREFIX) == 4
    for stmt in schema.CONSTRAINTS:
        assert "IF NOT EXISTS" in stmt and "IS UNIQUE" in stmt


def test_expected_counts_are_consistent_with_each_other():
    assert sum(schema.EXPECTED_NODE_COUNTS.values()) == 44
    assert sum(schema.EXPECTED_REL_COUNTS.values()) == 44
    assert set(schema.EXPECTED_REL_COUNTS) == set(schema.REL_ENDPOINTS)


def test_every_alias_and_ambiguous_candidate_exists_in_graph_data(conditions):
    from knowledge_graph.queries import ALIASES, AMBIGUOUS
    names = {c["name"] for c in conditions}
    assert set(ALIASES.values()) <= names
    for cands in AMBIGUOUS.values():
        assert set(cands) <= names


# ---------- the validator must REJECT bad data ----------
def _mutated(nodes, rels, *, node_change=None, rel_change=None, add_node=None, add_rel=None):
    n, r = copy.deepcopy(nodes), copy.deepcopy(rels)
    if node_change:
        n[0].update(node_change)
    if rel_change:
        r[0].update(rel_change)
    if add_node:
        n.append(add_node)
    if add_rel:
        r.append(add_rel)
    return n, r


BAD_CASES = {
    "unknown_label":          dict(node_change={"label": "Drug"}),
    "prefix_mismatch":        dict(node_change={"node_id": "S01"}),
    "bad_id_format":          dict(node_change={"node_id": "C1"}),
    "empty_name":             dict(node_change={"name": "  "}),
    "empty_description":      dict(node_change={"description": ""}),
    "unknown_relationship":   dict(rel_change={"relationship": "CURES"}),
    "missing_endpoint":       dict(rel_change={"target_id": "C99"}),
    "bad_source_document":    dict(rel_change={"source_document": "Wikipedia"}),
    "missing_page":           dict(rel_change={"source_page": ""}),
    "missing_evidence":       dict(rel_change={"supporting_evidence": ""}),
}


@pytest.mark.parametrize("case", BAD_CASES)
def test_validator_rejects_bad_data(nodes, rels, case):
    n, r = _mutated(nodes, rels, **BAD_CASES[case])
    with pytest.raises(ValueError):
        populate.validate(n, r)


def test_validator_rejects_duplicate_node_id(nodes, rels):
    dup = dict(nodes[0], name="Another name")
    with pytest.raises(ValueError, match="duplicate node_id"):
        populate.validate(nodes + [dup], rels)


def test_validator_rejects_duplicate_name_case_insensitive(nodes, rels):
    dup = dict(nodes[0], node_id="C99", name=nodes[0]["name"].upper())
    with pytest.raises(ValueError, match="duplicate name"):
        populate.validate(nodes + [dup], rels)


def test_validator_rejects_wrong_endpoint_labels(nodes, rels):
    # HAS_SYMPTOM must go Condition -> Symptom, not Condition -> RiskFactor
    bad = dict(rels[0], relationship="HAS_SYMPTOM", source_id="C01", target_id="R01")
    with pytest.raises(ValueError, match="wrong endpoint labels"):
        populate.validate(nodes, rels + [bad])


def test_validator_rejects_duplicate_relationship(nodes, rels):
    with pytest.raises(ValueError, match="duplicate relationship"):
        populate.validate(nodes, rels + [dict(rels[0])])
