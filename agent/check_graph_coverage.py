
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_CONDITIONS = ["type 1 diabetes", "type 2 diabetes", "gestational diabetes", "prediabetes", "DKA", "hypoglycemia"]
QUERY_TYPES = ["symptoms", "risk_factors", "screening_tests", "overview"]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--conditions", nargs="*", default=DEFAULT_CONDITIONS)
    parser.add_argument("--show-relations", action="store_true", help="also list the relationship names found by `overview`")
    args = parser.parse_args(argv)

    from agent.tool_node import run_tool_safely

    print(f"{'condition':<24}" + "".join(f"{q:>18}" for q in QUERY_TYPES))
    notes = []
    for cond in args.conditions:
        row = f"{cond:<24}"
        counts = {}
        for qt in QUERY_TYPES:
            env = run_tool_safely("query_diabetes_graph", {"condition": cond, "query_type": qt})
            if not env["ok"]:
                cell = "ERROR"
                notes.append(f"{cond}/{qt}: {env['error']['code']}: {env['error']['message'][:120]}")
            else:
                data = env["data"]
                cell = f"{data['status']}({data.get('count', len(data.get('relationships', [])))})"
                counts[qt] = (data["status"], data.get("count", 0))
                if args.show_relations and qt == "overview" and data.get("relationships"):
                    names = sorted({r["relation"] for r in data["relationships"]})
                    notes.append(f"{cond} overview relationship names: {', '.join(names)}")
            row += f"{cell:>18}"
        print(row)
        ov = counts.get("overview", ("", 0))[1]
        specific = sum(counts.get(q, ("", 0))[1] for q in QUERY_TYPES[:3])
        if ov and not specific:
            notes.append(f"{cond}: `overview` has {ov} relationships but the three specific query types return none -> "
                         "check the relationship names/direction used in knowledge_graph/queries.py (cause 2).")
        if counts and not any(c for _, c in counts.values()):
            notes.append(f"{cond}: no relationships at all -> data not loaded for this entity (cause 1) or name not matched (cause 3).")
    if notes:
        print("\nFindings:")
        for n in notes:
            print(" -", n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
