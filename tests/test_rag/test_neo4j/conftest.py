"""Shared fixtures for the Neo4j (knowledge graph) tests.

Two kinds of tests live in this folder:
  * offline tests  - need no database (CSV validation, mocked query logic)
  * live tests     - need a running Neo4j with the graph imported
                     (python -m knowledge_graph.populate); they are SKIPPED
                     automatically when the database is not reachable.
"""
import csv
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "neo4j" / "data"


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="session")
def nodes():
    return _read(DATA_DIR / "nodes.csv")


@pytest.fixture(scope="session")
def rels():
    return _read(DATA_DIR / "relationships.csv")


@pytest.fixture(scope="session")
def conditions(nodes):
    return [n for n in nodes if n["label"] == "Condition"]


@pytest.fixture(scope="session")
def live_db():
    """Skip live tests when Neo4j is not reachable or the graph is empty."""
    try:
        from knowledge_graph.connection import get_driver, read_session
        get_driver().verify_connectivity()
        with read_session() as s:
            n = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Neo4j not reachable ({type(exc).__name__}): live tests skipped")
    if n == 0:
        pytest.skip("Neo4j is reachable but empty: run `python -m knowledge_graph.populate`")
    return True
