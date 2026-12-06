"""Pure helpers of the LangGraph adapter, tested with stand-in message objects (no agent import)."""
import json
from types import SimpleNamespace as NS

from integration import langgraph_backend as lg
from integration.agent_interface import normalize_response


def ai_msg(tool_calls=None, final=False):
    return NS(type="ai", tool_calls=tool_calls or [], additional_kwargs={"kind": "final"} if final else {}, content="")


def tool_msg(call_id, envelope):
    return NS(type="tool", tool_call_id=call_id, content=json.dumps(envelope), additional_kwargs={})


def human(text="q"):
    return NS(type="human", content=text, additional_kwargs={})


RAG_ENV = {"tool": lg.TOOL_RAG, "ok": True, "data": {"status": "ok", "passages": [{}, {}, {}]},
           "sources": [{"title": "CDC Basics", "locator": "page 3"}], "error": None}
GRAPH_ENV = {"tool": lg.TOOL_GRAPH, "ok": True, "data": {"status": "no_data", "count": 0, "entity": "prediabetes"}, "sources": [], "error": None}
FAIL_ENV = {"tool": lg.TOOL_RAG, "ok": False, "data": None, "sources": [], "error": {"code": "tool_failed", "message": "Timed out"}}
ML_ENV = {"tool": lg.TOOL_ML, "ok": True, "data": {"status": "missing_inputs", "missing_inputs": [{}, {}]}, "sources": [], "error": None}


def conversation():
    return [
        human("old question"), ai_msg(final=True),  # previous request
        human("new question"),
        ai_msg([{"id": "c1", "name": lg.TOOL_RAG, "args": {"query": "risk factors", "top_k": 4}}]), tool_msg("c1", RAG_ENV),
        ai_msg([{"id": "c2", "name": lg.TOOL_GRAPH, "args": {"condition": "prediabetes", "query_type": "risk_factors"}}]), tool_msg("c2", GRAPH_ENV),
        ai_msg(final=True),  # this request's final answer
    ]


def test_finished_request_only_includes_its_own_tools():
    history = lg.build_tool_history(conversation(), finished=True)
    assert [h["name"] for h in history] == [lg.TOOL_RAG, lg.TOOL_GRAPH]


def test_waiting_request_uses_everything_after_last_final():
    msgs = conversation()[:-1] + [ai_msg()]  # no new final answer: agent asked a question
    msgs = msgs[:2] + msgs[2:]
    assert [h["name"] for h in lg.build_tool_history(msgs, finished=False)] == [lg.TOOL_RAG, lg.TOOL_GRAPH]


def test_no_tools_gives_an_empty_list_not_none():
    msgs = [human("hi"), ai_msg(final=True)]
    assert lg.build_tool_history(msgs, finished=True) == []


def test_summaries_come_from_real_envelope_data_only():
    rag, graph = lg.build_tool_history(conversation(), finished=True)
    assert rag["ok"] is True and "3 passage" in rag["output_summary"] and rag["sources"] == RAG_ENV["sources"]
    assert 'search "risk factors"' in rag["input_summary"]
    assert "no_data" in graph["output_summary"] and "0 relationship" in graph["output_summary"]
    assert "condition: prediabetes" in graph["input_summary"]


def test_failed_tool_reports_error_not_output():
    msgs = [human(), ai_msg([{"id": "x", "name": lg.TOOL_RAG, "args": {"query": "q"}}]), tool_msg("x", FAIL_ENV), ai_msg(final=True)]
    item = lg.build_tool_history(msgs, finished=True)[0]
    assert item["ok"] is False and item["output_summary"] is None and item["error"] == "tool_failed: Timed out"


def test_ml_inputs_expose_field_names_but_never_values():
    msgs = [human(), ai_msg([{"id": "m", "name": lg.TOOL_ML, "args": {"age": 61, "bmi": 31.4, "hypertension": True, "gender": None}}]),
            tool_msg("m", ML_ENV), ai_msg(final=True)]
    item = lg.build_tool_history(msgs, finished=True)[0]
    assert "age" in item["input_summary"] and "bmi" in item["input_summary"] and "gender" not in item["input_summary"]
    assert "61" not in item["input_summary"] and "31.4" not in item["input_summary"]
    assert "2 value(s) still needed" in item["output_summary"]


def test_tool_call_without_result_is_still_listed_with_unknown_state():
    msgs = [human(), ai_msg([{"id": "z", "name": lg.TOOL_RAG, "args": {"query": "q"}}]), ai_msg(final=True)]
    item = lg.build_tool_history(msgs, finished=True)[0]
    assert item["ok"] is None and item["output_summary"] is None and item["error"] is None


def test_unknown_tool_uses_generic_input_summary():
    assert lg.summarize_input("brand_new_tool", {"b": 1, "a": 2}) == "arguments: a, b"
    assert lg.summarize_input("brand_new_tool", {}) is None


def test_history_feeds_normalization_end_to_end():
    history = lg.build_tool_history(conversation(), finished=True)
    r = normalize_response({"status": "finished", "message": "m", "iterations": 3, "limit_reached": False,
                            "tool_history": history, "tools_used": [h["name"] for h in history]})
    assert r.tools_used == [lg.TOOL_RAG, lg.TOOL_GRAPH] and r.tool_history[0].sources == ("CDC Basics (page 3)",)


def test_project_root_detection(tmp_path, monkeypatch):
    (tmp_path / "agent").mkdir()
    (tmp_path / "agent" / "graph.py").write_text("")
    monkeypatch.setenv(lg.PROJECT_ROOT_ENV, str(tmp_path))
    assert lg.find_project_root() == tmp_path
    monkeypatch.setenv(lg.PROJECT_ROOT_ENV, str(tmp_path / "nowhere"))
    assert lg.find_project_root() is None or lg.find_project_root() != tmp_path
