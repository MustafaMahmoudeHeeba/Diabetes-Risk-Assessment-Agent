
from __future__ import annotations

import sys
import uuid
from typing import Callable, Optional

BANNER = (
    "Diabetes Knowledge Assistant - documents + knowledge graph (educational only, not medical advice)\n"
    "Type your question. Commands: /new = new conversation, exit or quit = leave.\n"
)


def main(run_agent_fn: Optional[Callable[..., dict]] = None, input_fn: Callable[[str], str] = input) -> int:
    """Chat loop. ``run_agent_fn`` and ``input_fn`` can be replaced in tests."""
    if run_agent_fn is None:
        from .graph import run_agent as run_agent_fn  # imported late so --help style errors stay readable
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows consoles / Arabic text
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print(BANNER)
    thread_id = uuid.uuid4().hex
    waiting = False
    while True:
        try:
            text = input_fn("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye.")
            return 0
        if not text:
            continue
        low = text.lower()
        if low in ("exit", "quit"):
            print("Goodbye.")
            return 0
        if low == "/new":
            thread_id, waiting = uuid.uuid4().hex, False
            print("Started a new conversation.\n")
            continue
        try:
            result = run_agent_fn(text, thread_id, waiting)
        except KeyboardInterrupt:
            print("\n(cancelled)")
            continue
        except Exception as exc:  # run_agent should never raise; stay safe anyway
            print(f"Sorry, something went wrong ({type(exc).__name__}). Please try again.\n")
            continue
        waiting = result.get("status") == "waiting_for_user"
        print(f"\nAssistant: {result.get('message', '')}\n")
        if result.get("limit_reached"):
            print("(Step limit reached for this request.)\n")


if __name__ == "__main__":
    raise SystemExit(main())
