"""Schema definition: node labels, relationship types, constraints (spec 1.2, 1.3, 5.1)."""
from knowledge_graph.connection import write_session

# label -> expected node_id prefix
LABEL_PREFIX = {
    "Condition": "C",
    "Symptom": "S",
    "RiskFactor": "R",
    "ScreeningTest": "T",
}

# relationship type -> (source label, target label)
REL_ENDPOINTS = {
    "HAS_SYMPTOM": ("Condition", "Symptom"),
    "HAS_RISK_FACTOR": ("Condition", "RiskFactor"),
    "TESTED_BY": ("Condition", "ScreeningTest"),
    "CAN_LEAD_TO": ("Condition", "Condition"),
    "ASSOCIATED_WITH": ("Condition", "Condition"),
}

# expected counts after a full import (spec 7.3)
EXPECTED_NODE_COUNTS = {"Condition": 15, "RiskFactor": 8, "ScreeningTest": 7, "Symptom": 14}
EXPECTED_REL_COUNTS = {
    "ASSOCIATED_WITH": 2,
    "CAN_LEAD_TO": 10,
    "HAS_RISK_FACTOR": 8,
    "HAS_SYMPTOM": 15,
    "TESTED_BY": 9,
}

CONSTRAINTS = [
    f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
    f"FOR (n:{label}) REQUIRE n.node_id IS UNIQUE"
    for label in LABEL_PREFIX
]


def create_constraints() -> None:
    with write_session() as session:
        for stmt in CONSTRAINTS:
            session.run(stmt)
