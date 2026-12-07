"""Import neo4j/data/nodes.csv and relationships.csv into Neo4j.

Run from the project root:
    python -m knowledge_graph.populate            # add / update (MERGE, no duplicates)
    python -m knowledge_graph.populate --reset    # wipe the graph first, then import

Use --reset whenever the CSVs REMOVE or CHANGE an existing relationship
(MERGE can add and update, but it never deletes old relationships).

Rows are read in Python and sent as query parameters (UNWIND), so the files do
NOT have to be copied into the Neo4j import directory.
"""
import csv
import re
import sys
from pathlib import Path

from config import settings
from knowledge_graph import schema
from knowledge_graph.connection import close_driver, read_session, write_session

DATA_DIR = settings.PROJECT_ROOT / "neo4j" / "data"
NODES_CSV = DATA_DIR / "nodes.csv"
RELS_CSV = DATA_DIR / "relationships.csv"
ALLOWED_DOCS = {
    "CDC_Prediabetes_T2D",
    "NIDDK_Type1",
    "CDC_Type2",
    "NIDDK_Type2",
    "NIDDK_RiskFactors_T2D",
    "NIDDK_InsulinResistance_Prediabetes",
    "NIDDK_Tests_Diagnosis",
}


def _read_csv(path: Path) -> list:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def validate(nodes: list, rels: list) -> None:
    """Spec 7.1 checks. Raises ValueError on the first data error."""
    ids = {}
    names = set()
    for n in nodes:
        nid, label = n["node_id"], n["label"]
        if label not in schema.LABEL_PREFIX:
            raise ValueError(f"{nid}: unknown label {label!r}")
        if not re.fullmatch(r"[CSRTM][0-9]{2}", nid) or nid[0] != schema.LABEL_PREFIX[label]:
            raise ValueError(f"{nid}: node_id does not match label {label}")
        if not n["name"].strip() or not n["description"].strip():
            raise ValueError(f"{nid}: empty name or description")
        if nid in ids:
            raise ValueError(f"{nid}: duplicate node_id")
        if n["name"].lower() in names:
            raise ValueError(f"{nid}: duplicate name {n['name']!r}")
        ids[nid] = label
        names.add(n["name"].lower())

    seen = set()
    for r in rels:
        rtype, s, t = r["relationship"], r["source_id"], r["target_id"]
        if rtype not in schema.REL_ENDPOINTS:
            raise ValueError(f"{s}->{t}: unknown relationship {rtype!r}")
        if s not in ids or t not in ids:
            raise ValueError(f"{s}-[{rtype}]->{t}: endpoint missing from nodes.csv")
        if (ids[s], ids[t]) != schema.REL_ENDPOINTS[rtype]:
            raise ValueError(f"{s}-[{rtype}]->{t}: wrong endpoint labels")
        if (s, rtype, t) in seen:
            raise ValueError(f"{s}-[{rtype}]->{t}: duplicate relationship")
        seen.add((s, rtype, t))
        if r["source_document"] not in ALLOWED_DOCS:
            raise ValueError(f"{s}-[{rtype}]->{t}: bad source_document")
        if not r["source_page"].strip() or not r["supporting_evidence"].strip():
            raise ValueError(f"{s}-[{rtype}]->{t}: missing source_page/evidence")
        if not r.get("source_url", "").startswith("https://"):
            raise ValueError(f"{s}-[{rtype}]->{t}: missing or invalid source_url")


def reset_graph() -> None:
    """Delete every node and relationship (the graph is rebuilt from the CSVs)."""
    with write_session() as session:
        session.run("MATCH (n) DETACH DELETE n")


def import_nodes(nodes: list) -> None:
    with write_session() as session:
        for label in schema.LABEL_PREFIX:  # label comes from our fixed whitelist
            rows = [n for n in nodes if n["label"] == label]
            session.run(
                f"UNWIND $rows AS row "
                f"MERGE (n:{label} {{node_id: row.node_id}}) "
                f"SET n.name = row.name, n.description = row.description",
                rows=rows,
            )


def import_relationships(rels: list) -> None:
    with write_session() as session:
        for rtype, (src_label, tgt_label) in schema.REL_ENDPOINTS.items():
            rows = [r for r in rels if r["relationship"] == rtype]
            session.run(
                f"UNWIND $rows AS row "
                f"MATCH (s:{src_label} {{node_id: row.source_id}}) "
                f"MATCH (t:{tgt_label} {{node_id: row.target_id}}) "
                f"MERGE (s)-[r:{rtype}]->(t) "
                f"SET r.source_document = row.source_document, "
                f"    r.source_page = row.source_page, "
                f"    r.source_url = row.source_url, "
                f"    r.supporting_evidence = row.supporting_evidence, "
                f"    r.needs_verification = row.supporting_evidence STARTS WITH '[VERIFY]'",
                rows=rows,
            )


def verify_counts() -> bool:
    """Spec 7.3 post-import checks."""
    with read_session() as session:
        node_counts = {r["label"]: r["n"] for r in session.run(
            "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n")}
        rel_counts = {r["rel"]: r["n"] for r in session.run(
            "MATCH ()-[r]->() RETURN type(r) AS rel, count(*) AS n")}
        isolated = [r["node_id"] for r in session.run(
            "MATCH (n) WHERE NOT (n)--() RETURN n.node_id AS node_id")]
        incomplete = session.run(
            "MATCH ()-[r]->() WHERE r.source_document IS NULL OR r.source_page IS NULL "
            "OR r.supporting_evidence IS NULL RETURN count(r) AS c").single()["c"]

    ok = (node_counts == schema.EXPECTED_NODE_COUNTS
          and rel_counts == schema.EXPECTED_REL_COUNTS
          and not isolated and incomplete == 0)
    print("Nodes:", node_counts)
    print("Relationships:", rel_counts)
    print("Isolated nodes:", isolated or "none")
    print("Relationships missing provenance:", incomplete)
    return ok


def main() -> int:
    nodes, rels = _read_csv(NODES_CSV), _read_csv(RELS_CSV)
    validate(nodes, rels)
    print(f"CSV validation passed ({len(nodes)} nodes, {len(rels)} relationships).")
    if "--reset" in sys.argv[1:]:
        reset_graph()
        print("Graph wiped (--reset).")
    schema.create_constraints()
    import_nodes(nodes)
    import_relationships(rels)
    ok = verify_counts()
    print("IMPORT OK" if ok else
          "IMPORT FINISHED BUT COUNTS DO NOT MATCH - if the CSVs changed existing "
          "relationships, re-run with --reset")
    close_driver()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
