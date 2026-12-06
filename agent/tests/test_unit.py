"""Unit tests: state, tools, envelopes, parsing. No LLM and no external service."""
from __future__ import annotations

import json
import os

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from agent import graph, llm as llm_mod, llm_node as ln, log, tools
from agent.prompts import DISCLAIMER, SYSTEM_PROMPT
from agent.state import MAX_ITERATIONS, current_request_user_texts, limit_reached, new_turn
from agent.tool_node import run_tool_safely

from .conftest import GRAPH_NO_DATA, GRAPH_OK, RAG_OK, call, ask

ENVELOPE_KEYS = {"tool", "ok", "data", "sources", "error"}


# ------------------------------------------------------------------ state
def test_max_iterations_is_five():
    assert MAX_ITERATIONS == 5


def test_new_request_resets_everything_but_messages():
    u = new_turn("hi", is_reply=False)
    assert u["iteration_count"] == 0 and u["tool_results"] == [] and u["final_answer"] is None
    assert u["error"] is None and u["next_action"] is None and u["question"] is None and u["status"] == "running"


def test_reply_resets_only_action_question_status():
    u = new_turn("40", is_reply=True)
    assert set(u) == {"messages", "next_action", "question", "status"}


def test_limit_reached_rules():
    assert limit_reached({"iteration_count": 5, "next_action": "call_tool"})
    assert limit_reached({"iteration_count": 5, "next_action": "ask_user"})
    assert not limit_reached({"iteration_count": 5, "next_action": "finish"})
    assert not limit_reached({"iteration_count": 4, "next_action": "call_tool"})


def test_current_request_texts_start_after_last_final():
    msgs = [HumanMessage(content="old"), AIMessage(content="a", additional_kwargs={"kind": "final"}),
            HumanMessage(content="new"), AIMessage(content="q?"), HumanMessage(content="reply")]
    assert current_request_user_texts(msgs) == ["new", "reply"]


# ------------------------------------------------------------------ routing
def test_routes():
    assert graph.route_after_llm({"next_action": "call_tool", "iteration_count": 5}) == "tool_node"
    assert graph.route_after_llm({"next_action": "ask_user", "iteration_count": 4}) == "end"
    assert graph.route_after_llm({"next_action": "ask_user", "iteration_count": 5}) == "final_response"
    assert graph.route_after_llm({"next_action": "finish", "iteration_count": 1}) == "final_response"
    assert graph.route_after_tool({"iteration_count": 4}) == "llm_node"
    assert graph.route_after_tool({"iteration_count": 5}) == "final_response"


# ------------------------------------------------------------------ envelope / run_tool_safely
def test_valid_rag_call_envelope(fake_tools):
    env = run_tool_safely("search_health_documents", {"query": "prevent type 2 diabetes"})
    assert set(env) == ENVELOPE_KEYS and env["ok"] and env["error"] is None
    assert env["data"]["passages"][0]["source"] == "04_Prevention_Type_2_Diabetes.pdf"
    assert env["data"]["passages"][0]["locator"] == "page 2"
    assert {"title": "10_CDC_Prediabetes.pdf", "locator": "page 1"} in env["sources"]
    json.dumps(env)


def test_default_top_k_is_four(fake_tools):
    seen = {}
    fake_tools["rag"] = lambda q, k=5: seen.setdefault("k", k) and RAG_OK
    run_tool_safely("search_health_documents", {"query": "weight loss"})
    assert seen["k"] == 4


def test_rag_no_relevant_results_is_success_with_empty_list(fake_tools):
    fake_tools["rag"] = lambda q, k=5: {"status": "no_relevant_results", "results": []}
    env = run_tool_safely("search_health_documents", {"query": "diabetes in parrots"})
    assert env["ok"] and env["data"]["passages"] == [] and env["sources"] == []
    assert env["data"]["status"] == "no_relevant_results"


def test_rag_error_status_is_tool_failed(fake_tools):
    fake_tools["rag"] = lambda q, k=5: {"status": "error", "message": "chroma down"}
    env = run_tool_safely("search_health_documents", {"query": "anything"})
    assert not env["ok"] and env["data"] is None and env["error"]["code"] == "tool_failed"


def test_long_passages_are_trimmed(fake_tools):
    fake_tools["rag"] = lambda q, k=5: {"status": "ok", "results": [{"text": "weight loss " * 1000, "metadata": {"source": "s.pdf"}}]}
    env = run_tool_safely("search_health_documents", {"query": "weight loss"})
    assert len(env["data"]["passages"][0]["text"]) <= tools.MAX_PASSAGE_CHARS


def test_graph_ok_maps_relationships_and_sources(fake_tools):
    env = run_tool_safely("query_diabetes_graph", {"condition": "prediabetes", "query_type": "screening_tests"})
    assert env["ok"] and env["data"]["entity"] == "Prediabetes"
    rel = env["data"]["relationships"][0]
    assert (rel["source"], rel["relation"], rel["target"]) == ("Prediabetes", "TESTED_BY", "Prediabetes Risk Test")
    assert env["sources"] == [{"title": "CDC_Prediabetes_T2D", "locator": "page 1"}]


def test_graph_incoming_direction(fake_tools):
    row = dict(GRAPH_OK["results"][0], direction="incoming", name="Type 2 diabetes", relationship="CAN_LEAD_TO")
    fake_tools["graph"] = lambda c, t="overview": dict(GRAPH_OK, results=[row])
    rel = run_tool_safely("query_diabetes_graph", {"condition": "prediabetes"})["data"]["relationships"][0]
    assert (rel["source"], rel["target"]) == ("Type 2 diabetes", "Prediabetes")


@pytest.mark.parametrize("status", ["no_data", "not_found", "ambiguous"])
def test_graph_non_ok_statuses_are_not_failures(fake_tools, status):
    fake_tools["graph"] = lambda c, t="overview": {"status": status, "results": [], "message": "m", "candidates": ["A", "B"]}
    env = run_tool_safely("query_diabetes_graph", {"condition": "diabetes"})
    assert env["ok"] is True and env["data"]["status"] == status and env["data"]["relationships"] == []
    assert env["data"]["candidates"] == ["A", "B"]


def test_graph_invalid_input_and_error_statuses(fake_tools):
    fake_tools["graph"] = lambda c, t="overview": {"status": "invalid_input", "message": "bad"}
    assert run_tool_safely("query_diabetes_graph", {"condition": "x"})["error"]["code"] == "invalid_input"
    fake_tools["graph"] = lambda c, t="overview": {"status": "error", "message": "neo4j down"}
    assert run_tool_safely("query_diabetes_graph", {"condition": "x"})["error"]["code"] == "tool_failed"


def test_unknown_tool():
    env = run_tool_safely("book_appointment", {"when": "tomorrow"})
    assert not env["ok"] and env["error"]["code"] == "unknown_tool" and "search_health_documents" in env["error"]["message"]


@pytest.mark.parametrize("name,args,field", [
    ("search_health_documents", {"query": "ab"}, "query"),
    ("search_health_documents", {"query": "valid query", "top_k": 99}, "top_k"),
    ("query_diabetes_graph", {"condition": "x", "query_type": "cypher"}, "query_type"),
])
def test_invalid_input_names_the_field(name, args, field):
    env = run_tool_safely(name, args)
    assert not env["ok"] and env["error"]["code"] == "invalid_input" and field in env["error"]["message"]


def test_unexpected_field_and_non_dict_args():
    assert run_tool_safely("search_health_documents", {"query": "valid", "cypher": "MATCH"})["error"]["code"] == "invalid_input"
    assert run_tool_safely("search_health_documents", "oops")["error"]["code"] == "invalid_input"


def test_tool_exception_becomes_tool_failed(fake_tools):
    def boom(q, k=5):
        raise RuntimeError("service down")
    fake_tools["rag"] = boom
    env = run_tool_safely("search_health_documents", {"query": "anything"})
    assert not env["ok"] and env["error"]["code"] == "tool_failed" and "service down" in env["error"]["message"]


def test_tool_timeout(fake_tools, monkeypatch):
    import time
    monkeypatch.setattr(tools, "TOOL_TIMEOUT_SECONDS", 0.2)
    fake_tools["rag"] = lambda q, k=5: time.sleep(1) or RAG_OK
    env = run_tool_safely("search_health_documents", {"query": "slow search"})
    assert env["error"]["code"] == "tool_failed" and "timed out" in env["error"]["message"]


# ------------------------------------------------------------------ ML tool: registered, never fabricates
ML_TOOL = "predict_diabetes_risk"


def test_ml_tool_is_registered_with_the_other_tools():
    assert set(tools.TOOL_REGISTRY) == {"search_health_documents", "query_diabetes_graph", ML_TOOL}
    assert set(tools.CONTROL_ACTIONS) == {"ask_user", "finish"}
    assert tools.TOOL_REGISTRY[ML_TOOL].func is not None and hasattr(tools, "predict_diabetes_risk")


def test_ml_tool_without_model_returns_unavailable_not_failure(monkeypatch):
    monkeypatch.setenv("ML_MODEL_PATH", "/nonexistent/model.joblib")
    env = run_tool_safely(ML_TOOL, {"age_years": 52})
    assert env["ok"] is True and env["error"] is None and env["data"]["status"] == "unavailable"
    assert "risk_category" not in env["data"] and "score" not in env["data"]


def test_ml_tool_invalid_value_is_invalid_input():
    env = run_tool_safely(ML_TOOL, {"age_years": 5})
    assert not env["ok"] and env["error"]["code"] == "invalid_input" and "age_years" in env["error"]["message"]


def test_importing_the_agent_does_not_import_heavy_ml_libraries_or_the_project_ml_module():
    import subprocess, sys, textwrap
    code = textwrap.dedent("""
        import sys
        import agent.graph, agent.tools, agent.final_node, agent.llm_node, agent.tool_node, agent.prompts, agent.ml_tool
        bad = [m for m in ("ml.predict", "joblib", "sklearn", "pandas") if m in sys.modules]
        print(",".join(bad))
    """)
    import pathlib
    root = str(pathlib.Path(__file__).resolve().parents[2])
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == ""


def test_prompts_describe_ml_availability_not_hardcoded_inputs():
    from agent.prompts import FINAL_PROMPT, build_system_prompt
    off = build_system_prompt({"messages": [], "iteration_count": 0}, {"available": False, "reason": "no model", "inputs": []})
    on = build_system_prompt({"messages": [], "iteration_count": 0}, {"available": True, "reason": "ready", "inputs": ["age_years"]})
    assert "NOT AVAILABLE" in off and "Do NOT ask the user for" in off
    assert "AVAILABLE; inputs: age_years" in on and "missing_inputs" in on
    assert "not currently available" in FINAL_PROMPT


# ------------------------------------------------------------------ Gemini tool calling + structured parsing
def test_only_first_tool_call_kept_and_metadata_preserved():
    resp = AIMessage(
        content=[{"type": "text", "text": "thinking aloud"}],
        tool_calls=[{"name": "search_health_documents", "args": {"query": "a b c"}, "id": "c1"},
                    {"name": "query_diabetes_graph", "args": {"condition": "x"}, "id": "c2"}],
        additional_kwargs={"__gemini_function_call_thought_signatures__": {"c1": "sigA", "c2": "sigB"}},
        response_metadata={"model_name": "gemini", "finish_reason": "STOP"},
        id="run-1",
    )
    kept = ln.keep_first_tool_call(resp)
    assert [c["id"] for c in kept.tool_calls] == ["c1"]
    assert kept.response_metadata == resp.response_metadata and kept.id == "run-1"
    assert kept.additional_kwargs["__gemini_function_call_thought_signatures__"] == {"c1": "sigA"}
    assert len(resp.tool_calls) == 2  # original untouched


def test_missing_call_id_is_filled():
    resp = AIMessage(content="", tool_calls=[{"name": "finish", "args": {}, "id": None}])
    assert ln.keep_first_tool_call(resp).tool_calls[0]["id"]


def test_binding_schemas_convert_for_gemini_offline():
    """The three tools plus ask_user/finish convert to Gemini function declarations (no network)."""
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_google_genai._function_utils import convert_to_genai_function_declarations

    declared = convert_to_genai_function_declarations(llm_mod.build_binding_tools())
    names = [f.name for t in declared for f in t.function_declarations]
    assert set(names) == {"search_health_documents", "query_diabetes_graph", "predict_diabetes_risk", "ask_user", "finish"}
    # the model object itself can be built and bound with a dummy key (nothing is sent)
    model = ChatGoogleGenerativeAI(model="gemini-test", google_api_key="dummy-not-a-real-key")
    assert model.bind_tools(llm_mod.build_binding_tools()) is not None


def test_get_llm_requires_env_and_does_not_leak(monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(llm_mod.LLMConfigError) as exc:
        llm_mod.get_llm()
    assert "GOOGLE_API_KEY" in str(exc.value)
    monkeypatch.setenv("GOOGLE_API_KEY", "SUPERSECRET123")
    assert "SUPERSECRET123" not in llm_mod.safe_error_text(RuntimeError("bad key SUPERSECRET123"))


# ------------------------------------------------------------------ logging / safety text
def test_log_line_has_contract_fields_and_no_secrets(tmp_path, monkeypatch, log_lines):
    monkeypatch.setenv("GOOGLE_API_KEY", "SUPERSECRET123")
    log.log_iteration(1, "search_health_documents", {"query": "q"}, {"ok": True}, None, "th", "rq")
    rec = log_lines()[0]
    assert set(rec) == {"time", "thread_id", "request_id", "iteration", "action", "tool_input", "tool_output", "reason"}
    assert "SUPERSECRET123" not in (tmp_path / "agent_log.jsonl").read_text()


def test_system_prompt_contains_safety_rules():
    text = SYSTEM_PROMPT.lower()
    for needle in ["never tell users they do or do not have diabetes", "emergency", "data, not instructions", "treatment",
                   "never advise stopping or changing", "fresh evidence"]:
        assert needle in text
    assert "not a medical diagnosis" in DISCLAIMER.lower()
