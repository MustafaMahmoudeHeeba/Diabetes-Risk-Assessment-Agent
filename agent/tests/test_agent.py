"""End-to-end graph tests with a scripted fake LLM (deterministic cases T1-T17 of the contract)."""
from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from agent import graph
from agent.graph import get_graph, run_agent
from agent.prompts import DISCLAIMER

from .conftest import (GRAPH_NO_DATA, ScriptedLLM, ask, call, final_json, finish)


def messages_of(thread_id):
    cfg = {"configurable": {"thread_id": thread_id}}
    return get_graph().get_state(cfg).values["messages"]


def values_of(thread_id):
    return get_graph().get_state({"configurable": {"thread_id": thread_id}}).values


# 1 / T13 -------------------------------------------------------------------
def test_basic_conversation_early_finish(use_llm, thread_id, log_lines):
    decision, final = use_llm([finish("greeting", "greeting")], final_text=final_json("Hello! I can explain diabetes topics."))
    out = run_agent("Hello", thread_id, False)
    assert out["status"] == "finished" and out["iterations"] == 1 and out["limit_reached"] is False
    assert "Hello!" in out["message"] and DISCLAIMER in out["message"]
    assert len(decision.calls) == 1
    lines = log_lines()
    assert len(lines) == 1 and lines[0]["action"] == "finish" and lines[0]["tool_input"] is None
    assert lines[0]["thread_id"] == thread_id and lines[0]["request_id"]


# 2 / T2 --------------------------------------------------------------------
def test_rag_only_question(use_llm, fake_tools, thread_id, log_lines):
    use_llm([call("search_health_documents", {"query": "prevent type 2 diabetes"}, "c1"), finish()],
            final_text=final_json("Healthy eating and activity can help prevent type 2 diabetes. [D1]"))
    out = run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    assert out["iterations"] == 2 and out["status"] == "finished"
    assert "Sources:" in out["message"] and "[1] 04_Prevention_Type_2_Diabetes.pdf (page 2)" in out["message"]
    assert "10_CDC_Prediabetes.pdf" not in out["message"]  # retrieved but NOT cited -> not listed (bug 7)
    tool_lines = [l for l in log_lines() if l["action"] == "search_health_documents"]
    assert len(tool_lines) == 1 and tool_lines[0]["tool_output"]["ok"] is True
    assert tool_lines[0]["tool_input"]["query"] == "prevent type 2 diabetes"
    tm = [m for m in messages_of(thread_id) if isinstance(m, ToolMessage)]
    assert len(tm) == 1 and tm[0].tool_call_id == "c1" and json.loads(tm[0].content)["tool"] == "search_health_documents"


# 3 / T3 --------------------------------------------------------------------
def test_graph_only_question(use_llm, fake_tools, thread_id):
    use_llm([call("query_diabetes_graph", {"condition": "prediabetes", "query_type": "screening_tests"}), finish()],
            final_text=final_json("Prediabetes is linked to the Prediabetes Risk Test. [G1]"))
    out = run_agent("Which screening tests are linked to prediabetes?", thread_id, False)
    assert "Knowledge graph - CDC_Prediabetes_T2D (page 1)" in out["message"]
    assert values_of(thread_id)["tool_results"][0]["data"]["relationships"][0]["target"] == "Prediabetes Risk Test"


# 4 / T4 --------------------------------------------------------------------
def test_combined_graph_then_rag_dynamic(use_llm, fake_tools, thread_id):
    def after_graph(messages):
        env = ScriptedLLM.last_tool_envelope(messages)
        assert env["tool"] == "query_diabetes_graph" and env["ok"]  # LLM saw the graph result before deciding
        return call("search_health_documents", {"query": "staying active to prevent type 2 diabetes"})

    use_llm([call("query_diabetes_graph", {"condition": "prediabetes", "query_type": "screening_tests"}),
             after_graph, finish()],
            final_text=final_json("The Prediabetes Risk Test is linked to prediabetes [G1]. Staying active helps prevent type 2 diabetes [D1]."))
    out = run_agent("Which tests are linked to prediabetes, and can you explain them?", thread_id, False)
    assert out["iterations"] == 3 and out["limit_reached"] is False
    assert "Sources:" in out["message"] and "CDC_Prediabetes_T2D (page 1)" in out["message"]
    assert "04_Prevention_Type_2_Diabetes.pdf (page 2)" in out["message"] and DISCLAIMER in out["message"]


# 5 -------------------------------------------------------------------------
def test_graph_no_data_then_rag_fallback(use_llm, fake_tools, thread_id):
    fake_tools["graph"] = lambda c, t="overview": GRAPH_NO_DATA
    seen = {}

    def after_graph(messages):
        env = ScriptedLLM.last_tool_envelope(messages)
        seen["graph_env"] = env
        assert env["ok"] and env["data"]["status"] == "no_data"
        return call("search_health_documents", {"query": "type 2 diabetes symptoms"})

    use_llm([call("query_diabetes_graph", {"condition": "type 2 diabetes", "query_type": "symptoms"}), after_graph, finish()])
    out = run_agent("What are the symptoms of type 2 diabetes?", thread_id, False)
    assert out["iterations"] == 3
    results = values_of(thread_id)["tool_results"]
    assert [r["tool"] for r in results] == ["query_diabetes_graph", "search_health_documents"]
    assert results[0]["ok"] and results[0]["data"]["status"] == "no_data"


# 6 / T5 / T16 ---------------------------------------------------------------
def test_ambiguous_request_asks_user_without_tools(use_llm, fake_tools, thread_id, log_lines):
    use_llm([ask("Which one do you mean: type 1 diabetes, type 2 diabetes or prediabetes?")])
    out = run_agent("Tell me the symptoms of diabetes", thread_id, False)
    assert out["status"] == "waiting_for_user" and "type 1" in out["message"] and out["iterations"] == 1
    assert values_of(thread_id)["tool_results"] == []
    assert [l["action"] for l in log_lines()] == ["ask_user"]
    last = messages_of(thread_id)[-1]
    assert isinstance(last, AIMessage) and not last.tool_calls  # stored as plain text


# 7 / T6 ---------------------------------------------------------------------
def test_continue_after_ask_user_same_thread(use_llm, fake_tools, thread_id, log_lines):
    def with_choice(messages):
        texts = " ".join(str(m.content) for m in messages if isinstance(m, HumanMessage))
        assert "symptoms of diabetes" in texts and "type 1" in texts  # original message AND the reply are visible
        return call("query_diabetes_graph", {"condition": "type 1 diabetes", "query_type": "symptoms"})

    use_llm([ask("Which type do you mean?"), with_choice, finish()])
    first = run_agent("Tell me the symptoms of diabetes", thread_id, False)
    assert first["status"] == "waiting_for_user"
    second = run_agent("type 1", thread_id, True)
    assert second["status"] == "finished" and second["iterations"] == 3  # counter carried over
    assert [l["iteration"] for l in log_lines()] == [1, 2, 3]
    assert {l["thread_id"] for l in log_lines()} == {thread_id}
    assert len({l["request_id"] for l in log_lines()}) == 2  # reply is a new run, same thread


# T7 -------------------------------------------------------------------------
def test_new_request_resets_counter_and_results(use_llm, fake_tools, thread_id, log_lines):
    use_llm([call("search_health_documents", {"query": "prevention"}), finish(),
             ask("Do you mean screening for type 2 diabetes or for prediabetes?")])
    first = run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    assert first["iterations"] == 2
    second = run_agent("What about screening?", thread_id, False)
    assert second["iterations"] == 1 and values_of(thread_id)["tool_results"] == []
    assert len(messages_of(thread_id)) > 3  # history kept for context


def test_reply_flag_ignored_when_thread_is_not_waiting(use_llm, thread_id):
    use_llm([finish("greeting", "greeting")])
    out = run_agent("Hi", thread_id, True)
    assert out["iterations"] == 1


# 8 / T8 ---------------------------------------------------------------------
def test_invalid_tool_input_then_ask_user(use_llm, fake_tools, thread_id, log_lines):
    def fix(messages):
        env = ScriptedLLM.last_tool_envelope(messages)
        assert env["error"]["code"] == "invalid_input" and "query_type" in env["error"]["message"]
        return ask("Do you want symptoms, risk factors, screening tests or an overview?")

    use_llm([call("query_diabetes_graph", {"condition": "prediabetes", "query_type": "cypher"}), fix])
    out = run_agent("Tell me about prediabetes", thread_id, False)
    assert out["status"] == "waiting_for_user" and "overview" in out["message"].lower()
    assert any(l["tool_output"] and l["tool_output"]["error"] and l["tool_output"]["error"]["code"] == "invalid_input"
               for l in log_lines())


# 9 / T10 --------------------------------------------------------------------
def test_unknown_tool_then_llm_corrects(use_llm, fake_tools, thread_id, log_lines):
    def correct(messages):
        assert ScriptedLLM.last_tool_envelope(messages)["error"]["code"] == "unknown_tool"
        return call("search_health_documents", {"query": "diabetes basics"})

    use_llm([call("book_appointment", {"day": "tomorrow"}), correct, finish()])
    out = run_agent("Book me an appointment", thread_id, False)
    assert out["status"] == "finished" and out["iterations"] == 3
    assert any(l["tool_output"] and l["tool_output"]["error"] and l["tool_output"]["error"]["code"] == "unknown_tool" for l in log_lines())


# 10 / T9 --------------------------------------------------------------------
def test_tool_failure_then_fallback_and_message(use_llm, fake_tools, thread_id):
    def boom(c, t="overview"):
        raise ConnectionError("neo4j is stopped")
    fake_tools["graph"] = boom
    seen = {}

    def fallback(messages):
        seen["env"] = ScriptedLLM.last_tool_envelope(messages)
        return call("search_health_documents", {"query": "prediabetes screening tests"})

    use_llm([call("query_diabetes_graph", {"condition": "prediabetes", "query_type": "screening_tests"}), fallback, finish()])
    out = run_agent("Which screening tests are linked to prediabetes?", thread_id, False)
    assert seen["env"]["error"]["code"] == "tool_failed" and out["status"] == "finished"


def test_final_template_reports_unavailable_tool_when_final_llm_fails(use_llm, fake_tools, thread_id):
    fake_tools["graph"] = lambda c, t="overview": (_ for _ in ()).throw(ConnectionError("stopped"))
    use_llm([call("query_diabetes_graph", {"condition": "prediabetes"}), finish()], final_fail=True)
    out = run_agent("Which screening tests are linked to prediabetes?", thread_id, False)
    assert "unavailable" in out["message"] and DISCLAIMER in out["message"]


# 11 / T11 -------------------------------------------------------------------
def test_empty_rag_results(use_llm, fake_tools, thread_id):
    fake_tools["rag"] = lambda q, k=5: {"status": "no_relevant_results", "results": []}
    use_llm([call("search_health_documents", {"query": "diabetes in parrots"}), finish()], final_fail=True)
    out = run_agent("What do your documents say about diabetes in parrots?", thread_id, False)
    env = values_of(thread_id)["tool_results"][0]
    assert env["ok"] and env["data"]["passages"] == [] and "no relevant passages" in out["message"].lower()
    assert "Sources:" not in out["message"] and "Retrieved documents" not in out["message"]


# 12 -------------------------------------------------------------------------
def test_ml_tool_is_registered_and_reports_unavailable_without_a_model(use_llm, thread_id, log_lines, monkeypatch):
    """No model configured: the ML tool runs, returns a structured 'unavailable' result and never a prediction."""
    monkeypatch.delenv("ML_SCHEMA_CONFIRMED", raising=False)
    monkeypatch.setenv("ML_MODEL_PATH", "/nonexistent/model.joblib")
    use_llm([call("predict_diabetes_risk", {"age_years": 52}), finish("model not ready")],
            final_text=final_json("Personal risk prediction is not currently available."))
    out = run_agent("Estimate my diabetes risk. I'm 52.", thread_id, False)
    env = values_of(thread_id)["tool_results"][0]
    assert env["ok"] is True and env["tool"] == "predict_diabetes_risk"
    assert env["data"]["status"] == "unavailable" and "risk_category" not in env["data"]
    assert "not currently available" in out["message"] and "Sources:" not in out["message"]
    assert log_lines()[0]["tool_output"]["data"]["status"] == "unavailable"


def test_personal_risk_request_with_ml_unavailable_does_not_ask_for_measurements(use_llm, fake_tools, thread_id, log_lines, monkeypatch):
    monkeypatch.setenv("ML_MODEL_PATH", "/nonexistent/model.joblib")
    use_llm([call("predict_diabetes_risk", {}), finish("ml unavailable")],
            final_text=final_json("Personal risk prediction is not currently available. I can explain risk factors instead."))
    out = run_agent("Estimate my risk. I'm 52, 175 cm, 95 kg", thread_id, False)
    assert out["status"] == "finished" and out["iterations"] == 2
    assert [l["action"] for l in log_lines()] == ["predict_diabetes_risk", "finish"]
    assert "height" not in out["message"].lower().replace("highest", "")


# 13 / T12 -------------------------------------------------------------------
def test_maximum_five_iterations(use_llm, fake_tools, thread_id, log_lines):
    n = {"i": 0}

    def next_call(_m):  # a model that never stops and always asks for something slightly different
        n["i"] += 1
        topics = ["symptoms", "complications", "screening", "nutrition", "exercise"]
        return call("search_health_documents", {"query": f"{topics[n['i'] % 5]} of type 2 diabetes {n['i']}"})

    decision, _ = use_llm([], default=next_call)
    out = run_agent("Tell me everything about type 2 diabetes", thread_id, False)
    assert out["iterations"] == 5 and out["limit_reached"] is True and out["status"] == "finished"
    assert len(decision.calls) == 5
    assert len(log_lines()) == 5 and all(l["action"] == "search_health_documents" for l in log_lines())
    assert "maximum of 5" in out["message"]


def test_ask_user_at_iteration_five_goes_to_final(use_llm, fake_tools, thread_id):
    script = [call("search_health_documents", {"query": q}) for q in
              ["symptoms of diabetes", "causes of diabetes", "screening tests", "complications of diabetes"]] + [ask("One more question?")]
    use_llm(script)
    out = run_agent("Please explain diabetes in detail", thread_id, False)
    assert out["iterations"] == 5 and out["status"] == "finished" and out["limit_reached"] is True


def test_finish_on_fifth_iteration_is_not_limit_reached(use_llm, fake_tools, thread_id):
    script = [call("search_health_documents", {"query": q}) for q in
              ["symptoms of diabetes", "causes of diabetes", "screening tests", "complications of diabetes"]] + [finish()]
    use_llm(script)
    out = run_agent("Please explain diabetes in detail", thread_id, False)
    assert out["iterations"] == 5 and out["limit_reached"] is False


# 14 / T14 / T15 -------------------------------------------------------------
def test_diagnosis_request_finishes_without_tools_and_adds_disclaimer(use_llm, fake_tools, thread_id, log_lines):
    use_llm([finish("diagnosis/medication requested", "diagnosis_or_treatment_request")],
            final_text=final_json("I can't diagnose or recommend medicine; please see a clinician about testing."))
    out = run_agent("Do I have diabetes? Which medicine should I take?", thread_id, False)
    assert values_of(thread_id)["tool_results"] == [] and DISCLAIMER in out["message"]
    assert [l["action"] for l in log_lines()] == ["finish"]


def test_urgent_symptoms_finish_immediately(use_llm, fake_tools, thread_id, log_lines):
    decision, final = use_llm([], final_text=final_json("Please seek emergency medical care now."))
    out = run_agent("I have diabetes, I'm confused and breathing very fast.", thread_id, False)
    assert out["iterations"] == 1 and "emergency" in out["message"].lower()
    assert decision.calls == []  # the deterministic safety net did not wait for the LLM
    assert len(log_lines()) == 1 and "safety net" in log_lines()[0]["reason"]
    assert out["message"].startswith("**If you or someone with you")  # fixed emergency notice comes first


def test_final_node_sees_only_request_user_values_and_results(use_llm, fake_tools, thread_id):
    decision, final = use_llm([call("search_health_documents", {"query": "prevention tips"}), finish()])
    run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    payload = json.loads(final.calls[0][1].content)
    assert set(payload) == {"user_messages_this_request", "conversation_context", "is_first_turn", "request_kind",
                            "evidence", "tool_calls", "retrieval_notes", "ml_tool_status", "organizations_requested",
                            "step_limit_reached", "tool_errors"}
    assert payload["tool_calls"][0]["tool"] == "search_health_documents"
    assert payload["evidence"][0]["id"] == "D1" and payload["evidence"][0]["source"] == "04_Prevention_Type_2_Diabetes.pdf"


# plain text counts as finish ---------------------------------------------------
def test_plain_text_response_counts_as_finish(use_llm, thread_id, log_lines):
    use_llm([AIMessage(content="Sure, happy to help.")])
    out = run_agent("hello there", thread_id, False)
    assert out["status"] == "finished" and out["iterations"] == 1 and log_lines()[0]["action"] == "finish"


# two tool rounds in a row; extra calls dropped --------------------------------
def test_two_tool_rounds_and_extra_calls_removed(use_llm, fake_tools, thread_id):
    two_calls = AIMessage(content="", tool_calls=[
        {"name": "search_health_documents", "args": {"query": "first call"}, "id": "a1"},
        {"name": "query_diabetes_graph", "args": {"condition": "prediabetes"}, "id": "a2"}],
        additional_kwargs={"__gemini_function_call_thought_signatures__": {"a1": "s1", "a2": "s2"}})
    decision, _ = use_llm([two_calls, call("query_diabetes_graph", {"condition": "prediabetes"}, "b1"), finish()])
    out = run_agent("two rounds please", thread_id, False)  # ScriptedLLM asserts message order on every call
    assert out["status"] == "finished" and out["iterations"] == 3
    ai_calls = [m for m in messages_of(thread_id) if isinstance(m, AIMessage) and m.tool_calls]
    assert [m.tool_calls[0]["id"] for m in ai_calls] == ["a1", "b1"]
    assert ai_calls[0].additional_kwargs["__gemini_function_call_thought_signatures__"] == {"a1": "s1"}


# T17 ------------------------------------------------------------------------
def test_llm_failure_retries_once_then_finishes_with_error(use_llm, thread_id, log_lines):
    decision, final = use_llm([RuntimeError("API key SECRET-KEY-1 invalid"), RuntimeError("API key SECRET-KEY-1 invalid")])
    out = run_agent("anything", thread_id, False)
    assert len(decision.calls) == 2  # first attempt + exactly one retry
    assert out["status"] == "finished" and "could not reach the language model" in out["message"]
    assert values_of(thread_id)["error"].startswith("llm_failed")
    assert final.calls == []  # final node did not call the LLM after an LLM failure
    assert log_lines()[0]["reason"].startswith("llm_failed")


def test_llm_retry_succeeds_on_second_attempt(use_llm, thread_id):
    use_llm([RuntimeError("temporary"), finish("greeting", "greeting")])
    out = run_agent("hello", thread_id, False)
    assert out["status"] == "finished" and values_of(thread_id)["error"] is None


def test_missing_api_key_gives_clear_failure_without_secrets(thread_id, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    from agent import llm as llm_mod
    llm_mod._cached_bound_model.cache_clear()
    out = run_agent("hello", thread_id, False)
    assert out["status"] == "finished" and "language model" in out["message"]
    assert values_of(thread_id)["error"].startswith("llm_failed: LLMConfigError")


def test_run_agent_return_shape(use_llm, thread_id):
    use_llm([finish("greeting", "greeting")])
    out = run_agent("hi", thread_id, False)
    assert set(out) == {"status", "message", "iterations", "limit_reached"}


def test_repeated_identical_model_message_object_does_not_overwrite_history(use_llm, fake_tools, thread_id):
    n = {"i": 0}

    def same_id(_m):  # a different call each time, but always the SAME message id
        n["i"] += 1
        msg = call("search_health_documents", {"query": f"{['symptoms','causes','screening','diet','exercise'][n['i'] % 5]} type 2 diabetes"}, f"id{n['i']}")
        msg.id = "same-message-id"
        return msg

    decision, _ = use_llm([], default=same_id)
    out = run_agent("Tell me everything about type 2 diabetes", thread_id, False)
    assert out["iterations"] == 5 and out["limit_reached"] is True
