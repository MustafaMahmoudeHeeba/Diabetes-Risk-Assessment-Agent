"""Shared fixtures: scripted fake LLM, fake tool functions, isolated logs and threads."""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agent import final_node, graph, llm_node, tools  # noqa: E402

# ----------------------------------------------------------------- AI message builders
def call(name, args=None, call_id=None):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args or {}, "id": call_id or f"id_{uuid.uuid4().hex[:8]}"}])


def ask(question):
    return call("ask_user", {"question": question})


def finish(reason="enough information", code="evidence_gathered"):
    return call("finish", {"reason": reason, "reason_code": code})


def final_json(answer, unanswered=None):
    """A final-answer LLM reply in the JSON format the final node expects."""
    return json.dumps({"answer": answer, "unanswered_parts": unanswered or []}, ensure_ascii=False)


def check_message_order(messages):
    """Gemini rule: a tool call is followed by exactly one ToolMessage with the same id."""
    msgs = [m for m in messages if not isinstance(m, SystemMessage)]
    for i, m in enumerate(msgs):
        if isinstance(m, AIMessage) and m.tool_calls:
            assert len(m.tool_calls) == 1, "more than one tool call was kept"
            nxt = msgs[i + 1] if i + 1 < len(msgs) else None
            assert isinstance(nxt, ToolMessage), "tool call not followed by a ToolMessage"
            assert nxt.tool_call_id == m.tool_calls[0]["id"]
            after = msgs[i + 2] if i + 2 < len(msgs) else None
            assert not (isinstance(after, ToolMessage) and after.tool_call_id == nxt.tool_call_id)
        if isinstance(m, ToolMessage):
            prev = msgs[i - 1]
            assert isinstance(prev, AIMessage) and prev.tool_calls and prev.tool_calls[0]["id"] == m.tool_call_id


class ScriptedLLM:
    """Fake chat model. ``script`` items: AIMessage, Exception, or callable(messages) -> AIMessage."""

    def __init__(self, script, default=None):
        self.script = list(script)
        self.default = default
        self.calls = []
        self.exhausted = False  # set when the code asked for more decisions than the test scripted

    def bind_tools(self, *a, **k):
        return self

    def invoke(self, messages, *a, **k):
        check_message_order(messages)
        self.calls.append(list(messages))
        item = self.script.pop(0) if self.script else self.default
        if item is None:
            self.exhausted = True
            raise AssertionError("ScriptedLLM script exhausted")
        if callable(item) and not isinstance(item, AIMessage):
            item = item(messages)
        if isinstance(item, BaseException):
            raise item
        return item

    @staticmethod
    def last_tool_envelope(messages):
        for m in reversed(messages):
            if isinstance(m, ToolMessage):
                return json.loads(m.content)
        return None


class FinalLLM:
    def __init__(self, text="Here is a short answer.", fail=False):
        self.text, self.fail, self.calls = text, fail, []

    def invoke(self, messages, *a, **k):
        self.calls.append(messages)
        if self.fail:
            raise RuntimeError("final llm down")
        return AIMessage(content=self.text)



@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_LOG_FILE", str(tmp_path / "agent_log.jsonl"))
    monkeypatch.setenv("AGENT_LOG_CONSOLE", "0")
    graph.reset_graph()
    yield
    graph.reset_graph()


@pytest.fixture
def log_lines(tmp_path):
    def read():
        path = tmp_path / "agent_log.jsonl"
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []

    return read


@pytest.fixture
def thread_id():
    return f"t-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def use_llm(monkeypatch, request):
    """Install a scripted decision LLM and a fake final-answer LLM.

    The test fails if the agent asked for more decisions than were scripted (so a swallowed
    'script exhausted' error can never make a test pass by accident). Pass ``allow_exhaust=True`` to opt out.
    """
    installed = []

    def install(script, default=None, final_text="Here is a short answer.", final_fail=False, allow_exhaust=False):
        decision = ScriptedLLM(script, default)
        final = FinalLLM(final_text, final_fail)
        monkeypatch.setattr(llm_node, "get_bound_model", lambda: decision)
        monkeypatch.setattr(final_node, "get_plain_model", lambda: final)
        if not allow_exhaust:
            installed.append(decision)
        return decision, final

    yield install
    for d in installed:
        assert not d.exhausted, "the agent requested more LLM decisions than the test scripted"


# ---- fake underlying tool functions (stand in for the existing rag / graph / ml modules)
RAG_OK = {
    "status": "ok",
    "results": [
        {"text": "Eating healthy and staying active can help prevent type 2 diabetes.",
         "metadata": {"source": "04_Prevention_Type_2_Diabetes.pdf", "page": 2}, "distance": 0.31},
        {"text": "Losing a small amount of weight lowers risk.",
         "metadata": {"source": "10_CDC_Prediabetes.pdf", "page": 1}, "distance": 0.42},
    ],
}
RAG_SYMPTOMS = {
    "status": "ok",
    "results": [
        {"text": "Common signs of diabetes include frequent urination, increased thirst and blurred vision.",
         "metadata": {"source": "01_Diabetes_Overview.pdf", "page": 3}, "distance": 0.2},
        {"text": "Unexplained weight loss and tiredness can also be symptoms.",
         "metadata": {"source": "01_Diabetes_Overview.pdf", "page": 4}, "distance": 0.3},
    ],
}
RAG_UNRELATED = {  # what a vector search returns for a topic the documents do not cover
    "status": "ok",
    "results": [
        {"text": "A healthy diet, regular exercise, a healthy body weight and avoiding tobacco help prevent type 2 diabetes.",
         "metadata": {"source": "04_Prevention_Type_2_Diabetes.pdf", "page": 2}, "distance": 0.6},
        {"text": "Physical activity and weight loss lower the risk of developing diabetes.",
         "metadata": {"source": "10_CDC_Prediabetes.pdf", "page": 1}, "distance": 0.62},
    ],
}
GRAPH_OK = {
    "status": "ok", "condition": {"node_id": "C03", "name": "Prediabetes"}, "query_type": "screening_tests",
    "count": 1,
    "results": [{"relationship": "TESTED_BY", "direction": "outgoing", "label": "ScreeningTest", "node_id": "T01",
                 "name": "Prediabetes Risk Test", "source_document": "CDC_Prediabetes_T2D", "source_page": "1",
                 "supporting_evidence": "Find out if you are at risk", "needs_verification": False}],
    "message": "1 screening test(s) found for Prediabetes.",
}
GRAPH_NO_DATA = {"status": "no_data", "condition": {"node_id": "C02", "name": "Type 2 diabetes"},
                 "query_type": "symptoms", "count": 0, "results": [],
                 "message": "No relationship data found. Use the vector search tool."}


@pytest.fixture
def fake_tools(monkeypatch):
    state = {"rag": lambda q, k=5: RAG_OK, "graph": lambda c, t="overview": GRAPH_OK}
    monkeypatch.setattr(tools, "_resolve_rag", lambda: (lambda q, k=5: state["rag"](q, k)))
    monkeypatch.setattr(tools, "_resolve_graph", lambda: (lambda c, t="overview": state["graph"](c, t)))
    return state
