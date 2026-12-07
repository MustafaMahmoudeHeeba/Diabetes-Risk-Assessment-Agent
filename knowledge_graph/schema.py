"""Schema definition: node labels, relationship types, constraints (spec 1.2, 1.3, 5.1)."""
from knowledge_graph.connection import write_session

# label -> expected node_id prefix
LABEL_PREFIX = {
    "Condition": "C",
    "Symptom": "S",
    "RiskFactor": "R",
    "ScreeningTest": "T",
    "Mechanism": "M",
}

# relationship type -> (source label, target label)
REL_ENDPOINTS = {
    "HAS_SYMPTOM": ("Condition", "Symptom"),
    "HAS_RISK_FACTOR": ("Condition", "RiskFactor"),
    "TESTED_BY": ("Condition", "ScreeningTest"),         # laboratory tests only
    "ASSESSED_BY": ("Condition", "ScreeningTest"),       # risk-assessment questionnaire (not a lab test)
    "CAN_LEAD_TO": ("Condition", "Condition"),
    "ASSOCIATED_WITH": ("Condition", "Condition"),       # co-occurrence only
    "MORE_COMMON_IN": ("Condition", "RiskFactor"),       # age-related association
    "HAS_BIOMARKER": ("Condition", "RiskFactor"),        # autoimmune marker, not a conventional risk factor
    "CAN_CAUSE": ("RiskFactor", "Condition"),            # e.g. too much insulin -> hypoglycemia
    "CONTRIBUTES_TO": ("Mechanism", "Condition"),        # e.g. insulin resistance -> type 2 diabetes
}

# expected counts after a full import
EXPECTED_NODE_COUNTS = {
    "Condition": 15, "Symptom": 15, "RiskFactor": 15, "ScreeningTest": 8, "Mechanism": 1,
}
EXPECTED_REL_COUNTS = {
    "ASSESSED_BY": 2,
    "ASSOCIATED_WITH": 2,
    "CAN_CAUSE": 1,
    "CAN_LEAD_TO": 10,
    "CONTRIBUTES_TO": 2,
    "HAS_BIOMARKER": 1,
    "HAS_RISK_FACTOR": 12,
    "HAS_SYMPTOM": 24,
    "MORE_COMMON_IN": 1,
    "TESTED_BY": 13,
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
