"""Checks every item of the TL's "مشاكل الجراف" document.

Put this file in  knowledge_graph/  and run from the project root:
    python -m knowledge_graph.verify_tl_fixes          # CSV + live Neo4j
    python -m knowledge_graph.verify_tl_fixes --csv    # CSV only (no Neo4j needed)
"""
import csv
import sys

from config import settings

DATA = settings.PROJECT_ROOT / "neo4j" / "data"
nodes = {r["node_id"]: r for r in csv.DictReader(open(DATA / "nodes.csv", encoding="utf-8"))}
rels = list(csv.DictReader(open(DATA / "relationships.csv", encoding="utf-8")))
RS = {(r["source_id"], r["relationship"], r["target_id"]) for r in rels}

fails = 0


def check(ok, text):
    global fails
    fails += 0 if ok else 1
    print(("[ OK ] " if ok else "[FAIL] ") + text)


print("== 1. New nodes ==")
want = {"R09": "RiskFactor", "R10": "RiskFactor", "R11": "RiskFactor", "R12": "RiskFactor",
        "R13": "RiskFactor", "R14": "RiskFactor", "R15": "RiskFactor", "S15": "Symptom",
        "M01": "Mechanism", "T08": "ScreeningTest"}
for i, lab in want.items():
    check(i in nodes and nodes[i]["label"] == lab, f"{i} exists as {lab}")

print("== 2. New relationships ==")
for r in ["R09", "R10", "R11", "R12", "R13", "R14", "R15"]:
    check(("C02", "HAS_RISK_FACTOR", r) in RS, f"C02 HAS_RISK_FACTOR {r}")
for s in ["S01", "S02", "S03", "S04", "S05", "S06", "S07", "S08", "S15"]:
    check(("C02", "HAS_SYMPTOM", s) in RS, f"C02 HAS_SYMPTOM {s}")
for c in ["C02", "C03"]:
    check(("M01", "CONTRIBUTES_TO", c) in RS, f"M01 CONTRIBUTES_TO {c}")
    for t in ["T03", "T04", "T08"]:
        check((c, "TESTED_BY", t) in RS, f"{c} TESTED_BY {t}")

print("== 3. Corrections ==")
check(("C03", "ASSESSED_BY", "T01") in RS and ("C02", "ASSESSED_BY", "T01") in RS, "T01 uses ASSESSED_BY")
check(("C03", "TESTED_BY", "T01") not in RS and ("C02", "TESTED_BY", "T01") not in RS, "no TESTED_BY to T01")
check(("R08", "CAN_CAUSE", "C06") in RS, "R08 CAN_CAUSE C06")
check(("C06", "HAS_RISK_FACTOR", "R08") not in RS, "old C06 HAS_RISK_FACTOR R08 removed")
check(("C01", "HAS_RISK_FACTOR", "R02") not in RS, "R02 no longer a risk factor of C01")
check(("C01", "HAS_RISK_FACTOR", "R03") not in RS, "R03 no longer a risk factor of C01")
for c in ["C14", "C15"]:
    print(f"[INFO] C01 ASSOCIATED_WITH {c} present={('C01','ASSOCIATED_WITH',c) in RS}  (manual: confirm source supports it)")

print("== 4. No duplicates / IDs / sources ==")
check(len(rels) == len(RS), "no duplicate relationships")
check(("C03", "CAN_LEAD_TO", "C02") in RS, "C03 CAN_LEAD_TO C02 exists once")
check(all(r["source_url"] and r["source_document"] for r in rels), "every relationship has a source")
missing = [r for r in rels if r["source_id"] not in nodes or r["target_id"] not in nodes]
check(not missing, "all relationship endpoints exist in nodes.csv")

print("== Still needs a HUMAN check (VERIFY items) ==")
for r in rels:
    if r["supporting_evidence"].startswith("[VERIFY]"):
        print(f"   [VERIFY] {r['source_id']} {r['relationship']} {r['target_id']}")
for k in [("C01", "CAN_LEAD_TO", "C07"), ("C01", "HAS_RISK_FACTOR", "R04"), ("C01", "HAS_RISK_FACTOR", "R05"),
          ("C05", "HAS_SYMPTOM", "S05"), ("C05", "HAS_SYMPTOM", "S12"), ("C05", "HAS_SYMPTOM", "S13"),
          ("C05", "HAS_SYMPTOM", "S14")]:
    print(f"   TL-listed, open the source and confirm: {k[0]} {k[1]} {k[2]}  present={k in RS}")

if "--csv" not in sys.argv:
    print("== 5. Live Neo4j matches the CSV ==")
    from knowledge_graph.connection import read_session
    try:
        with read_session() as s:
            n = s.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            r = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
            check(n == len(nodes), f"DB nodes = {n} (CSV {len(nodes)})")
            check(r == len(rels), f"DB relationships = {r} (CSV {len(rels)})")
            d = s.run("MATCH (a)-[r]->(b) WITH a,type(r) AS t,b,count(*) AS c WHERE c>1 RETURN count(*) AS x").single()["x"]
            check(d == 0, "no duplicate relationships in DB")
            ok = s.run("MATCH (:Condition {node_id:'C03'})-[:CAN_LEAD_TO]->(:Condition {node_id:'C02'}) RETURN count(*) AS x").single()["x"]
            check(ok == 1, "DB: Prediabetes CAN_LEAD_TO Type 2 diabetes")
    except Exception as e:
        check(False, f"Neo4j unreachable: {type(e).__name__}")

print(f"\n{'ALL CHECKS PASSED' if not fails else str(fails) + ' CHECK(S) FAILED'}")
sys.exit(1 if fails else 0)
