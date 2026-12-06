
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(PROJECT_ROOT / ".env")


RESULTS: list = []


def _line(ok: bool, label: str, detail: str = "") -> None:
    RESULTS.append(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {label}" + (f" - {detail}" if detail else ""))


def _preview(obj, limit: int = 600) -> str:
    text = json.dumps(obj, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "..."


def check_env() -> None:
    for name in ("GOOGLE_API_KEY", "GENERATION_MODEL_NAME", "NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"):
        _line(bool((os.getenv(name) or "").strip()), f".env variable {name}", "set" if os.getenv(name) else "MISSING")
    print(f"      model = {(os.getenv('GENERATION_MODEL_NAME') or '').strip(chr(34))!r}")


def check_gemini(live: bool) -> None:
    if not live:
        print("[SKIP] Gemini live call (add --gemini to run it; not counted as a failure)")
        return
    try:
        from agent.llm import get_llm

        reply = get_llm().invoke("Reply with the single word OK.")
        _line(True, "Gemini request", f"reply={str(reply.content)[:40]!r}")
    except Exception as exc:
        from agent.llm import safe_error_text

        _line(False, "Gemini request", safe_error_text(exc))


def check_neo4j() -> None:
    try:
        from neo4j import GraphDatabase

        from config import settings

        driver = GraphDatabase.driver(settings.NEO4J_URI, auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD))
        driver.verify_connectivity()
        driver.close()
        _line(True, "Neo4j connection", settings.NEO4J_URI)
    except Exception as exc:
        _line(False, "Neo4j connection", f"{type(exc).__name__}: {str(exc)[:200]}")


def check_chroma() -> None:
    try:
        import chromadb

        from config import settings

        client = chromadb.PersistentClient(path=str(settings.CHROMA_DIR))
        names = [c if isinstance(c, str) else c.name for c in client.list_collections()]
        if not names:
            _line(False, "ChromaDB", f"no collections in {settings.CHROMA_DIR} (run your ingestion first)")
            return
        for name in names:
            _line(True, f"ChromaDB collection '{name}'", f"{client.get_collection(name).count()} chunks")
    except Exception as exc:
        _line(False, "ChromaDB", f"{type(exc).__name__}: {str(exc)[:200]}")


def check_tools() -> None:
    from agent.tool_node import run_tool_safely

    samples = [
        ("search_health_documents", {"query": "How can type 2 diabetes be prevented?", "top_k": 2}),
        ("query_diabetes_graph", {"condition": "prediabetes", "query_type": "screening_tests"}),
    ]
    for name, args in samples:
        env = run_tool_safely(name, args)
        if env["ok"]:
            _line(True, f"tool {name}", _preview(env["data"], 300))
        else:
            _line(False, f"tool {name}", f"{env['error']['code']}: {env['error']['message']}")


def check_ml() -> None:
    try:
        from agent import ml_adapter, ml_config

        st = ml_adapter.get_status()
        draft = " (FEATURES in ml_config.py are still the DRAFT schema)" if ml_config.SCHEMA_IS_DRAFT else ""
        print(f"[{'OK' if st.available else 'INFO'}] ML tool - {'ready' if st.available else 'not available: ' + st.reason}{draft}")
    except Exception as exc:
        print(f"[INFO] ML tool status could not be read: {type(exc).__name__}")


def main() -> int:
    live = "--gemini" in sys.argv
    check_env()
    check_gemini(live)
    check_neo4j()
    check_chroma()
    check_tools()
    check_ml()
    failed = RESULTS.count(False)
    print()
    print("ALL CHECKS PASSED: Gemini key, Neo4j, ChromaDB, RAG tool and graph tool are working." if not failed
          else f"{failed} check(s) FAILED - see the [FAIL] lines above.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
