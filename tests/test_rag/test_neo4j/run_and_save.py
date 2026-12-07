"""Run the Neo4j tests and save a readable UTF-8 log.

From the project root:   python tests/test_neo4j/run_and_save.py
Output: tests/test_neo4j/neo4j_test_results.txt
(Start Neo4j and run `python -m knowledge_graph.populate` first, otherwise the
 22 live tests are reported as SKIPPED.)
"""
import datetime
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).with_name("neo4j_test_results.txt")
sys.path.insert(0, str(ROOT))

SAMPLE_CALLS = [
    ("type 1 diabetes", "symptoms"),
    ("DKA", "risk_factors"),
    ("prediabetes", "screening_tests"),
    ("type 2 diabetes", "overview"),
    ("diabetes", "symptoms"),
    ("gestational diabetes", "symptoms"),
    ("", "symptoms"),
    ("type 1 diabetes", "cures"),
]


def main() -> int:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_neo4j", "-v", "-rs", "--tb=short", "-p", "no:cacheprovider"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    lines = [
        "NEO4J KNOWLEDGE GRAPH TOOL - TEST LOG",
        f"Date    : {datetime.datetime.now():%Y-%m-%d %H:%M:%S}",
        f"Python  : {platform.python_version()} on {platform.system()}",
        "Command : python -m pytest tests/test_neo4j -v",
        "=" * 78, "", "PART 1 - PYTEST RESULTS", "-" * 78, proc.stdout, proc.stderr,
        "=" * 78, "", "PART 2 - SAMPLE TOOL CALLS (query_diabetes_graph)", "-" * 78,
    ]
    from knowledge_graph.queries import query_diabetes_graph
    for cond, qt in SAMPLE_CALLS:
        out = query_diabetes_graph(cond, qt)
        shown = dict(out, results=out["results"][:2])  # keep the log short
        lines += [f"\n>>> query_diabetes_graph({cond!r}, {qt!r})",
                  json.dumps(shown, indent=2, ensure_ascii=False),
                  f"(total results: {out['count']})"]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {OUT}")
    return proc.returncode


if __name__ == "__main__":
    sys.exit(main())
