
from __future__ import annotations

import json

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agent.graph import get_graph, run_agent

from .conftest import GRAPH_NO_DATA, GRAPH_OK, RAG_OK, RAG_SYMPTOMS, ask, call, final_json, finish


def values_of(thread_id):
    return get_graph().get_state({"configurable": {"thread_id": thread_id}}).values


def last_human(messages):
    return [m for m in messages if isinstance(m, HumanMessage)][-1].content


# --------------------------------------------------------------------------- bug 1 / 17
def test_repeated_question_cannot_finish_without_retrieval(use_llm, fake_tools, thread_id):
    """Bug 1: the model said 'already answered' and finished with no tool -> now rejected and re-asked, same iteration."""
    fake_tools["rag"] = lambda q, k=5: RAG_SYMPTOMS
    decision, final = use_llm(
        [
            call("search_health_documents", {"query": "common symptoms of diabetes"}), finish(),  # request 1
            finish("already answered", "evidence_gathered"),  # request 2: the bug
            call("search_health_documents", {"query": "common symptoms of diabetes"}), finish(),  # after correction
        ],
        final_text=final_json("Symptoms include frequent urination and thirst [D1]."),
    )
    q = "List the common signs and symptoms of diabetes."
    run_agent(q, thread_id, False)
    out = run_agent(q, thread_id, False)
    assert out["status"] == "finished" and out["iterations"] == 2  # the rejection did not cost an iteration
    results = values_of(thread_id)["tool_results"]
    assert len(results) == 1 and results[0]["tool"] == "search_health_documents"  # fresh retrieval this request
    assert "01_Diabetes_Overview.pdf (page 3)" in out["message"]
    assert "could not be retrieved" not in out["message"]
    retry_prompt = decision.calls[3]  # the corrective re-prompt
    assert isinstance(retry_prompt[-1], HumanMessage) and "Controller note" in retry_prompt[-1].content


def test_rephrased_question_gets_its_own_search(use_llm, fake_tools, thread_id):
    """Bug 17: a semantically equivalent rephrasing must not be rejected."""
    fake_tools["rag"] = lambda q, k=5: RAG_SYMPTOMS
    use_llm(
        [
            call("search_health_documents", {"query": "common signs and symptoms of diabetes"}), finish(),
            finish("same as before", "evidence_gathered"),
            call("search_health_documents", {"query": "symptoms experienced by people with diabetes"}), finish(),
        ],
        final_text=final_json("Common signs are frequent urination and increased thirst [D1]."),
    )
    run_agent("List the common signs and symptoms of diabetes.", thread_id, False)
    out = run_agent("What are the usual symptoms experienced by people with diabetes?", thread_id, False)
    assert out["status"] == "finished" and "01_Diabetes_Overview.pdf" in out["message"]
    assert len(values_of(thread_id)["tool_results"]) == 1


def test_two_bad_decisions_fall_back_to_a_clarifying_question_not_a_crash(use_llm, thread_id):
    use_llm([finish("done", "evidence_gathered"), finish("done again", "evidence_gathered")])
    out = run_agent("What are the symptoms of type 2 diabetes?", thread_id, False)
    assert out["status"] == "waiting_for_user" and "diabetes topic" in out["message"]
    assert out["iterations"] == 1


# --------------------------------------------------------------------------- follow-ups / continuity
def test_followup_sees_previous_turn_as_text_but_not_old_tool_results(use_llm, fake_tools, thread_id):
    fake_tools["rag"] = lambda q, k=5: RAG_SYMPTOMS
    captured = {}

    def second_request(messages):
        captured["msgs"] = list(messages)
        return call("search_health_documents", {"query": "symptoms of type 2 diabetes"})

    use_llm(
        [call("search_health_documents", {"query": "symptoms of type 1 diabetes"}), finish(), second_request, finish()],
        final_text=final_json("Type 2 symptoms include thirst [D1]."),
    )
    run_agent("What are the symptoms of type 1 diabetes?", thread_id, False)
    run_agent("What about type 2?", thread_id, False)
    msgs = captured["msgs"]
    assert isinstance(msgs[0], SystemMessage) and "do not greet again" in msgs[0].content
    humans = [m.content for m in msgs if isinstance(m, HumanMessage)]
    assert humans == ["What are the symptoms of type 1 diabetes?", "What about type 2?"]
    assert not any(isinstance(m, ToolMessage) for m in msgs)  # old evidence is not replayed
    assert not any(isinstance(m, AIMessage) and m.tool_calls for m in msgs)
    earlier_answer = [m for m in msgs if isinstance(m, AIMessage)][0].content
    assert "Disclaimer" not in earlier_answer and "Sources:" not in earlier_answer  # boilerplate stripped


def test_correction_type1_to_type2_is_a_new_request_with_context(use_llm, fake_tools, thread_id):
    captured = {}

    def correction(messages):
        captured["humans"] = [m.content for m in messages if isinstance(m, HumanMessage)]
        return call("query_diabetes_graph", {"condition": "type 2 diabetes", "query_type": "risk_factors"})

    use_llm(
        [call("query_diabetes_graph", {"condition": "type 1 diabetes", "query_type": "risk_factors"}), finish(), correction, finish()],
        final_text=final_json("Risk factors for type 2 ... [G1]"),
    )
    run_agent("What are the risk factors for type 1 diabetes?", thread_id, False)
    out = run_agent("I meant type 2, not type 1.", thread_id, False)
    assert captured["humans"][-1] == "I meant type 2, not type 1." and len(captured["humans"]) == 2
    assert out["status"] == "finished"
    assert values_of(thread_id)["tool_results"][0]["data"]["entity"]  # the second request ran its own graph call


def test_new_conversation_starts_fresh(use_llm, fake_tools):
    captured = {}

    def grab(messages):
        captured["msgs"] = list(messages)
        return call("search_health_documents", {"query": "prevent type 2 diabetes"})

    use_llm(
        [call("search_health_documents", {"query": "symptoms of diabetes"}), finish(), grab, finish()],
        final_text=final_json("ok [D1]"),
    )
    run_agent("What are the symptoms of diabetes?", "conv-A", False)
    run_agent("How can type 2 diabetes be prevented?", "conv-B", False)  # what /new does: a different thread id
    msgs = captured["msgs"]
    assert "first message of the conversation" in msgs[0].content
    assert [m.content for m in msgs if isinstance(m, HumanMessage)] == ["How can type 2 diabetes be prevented?"]
    assert values_of("conv-A")["messages"] != values_of("conv-B")["messages"]


def test_consecutive_questions_each_reset_counter_and_tool_results(use_llm, fake_tools, thread_id):
    use_llm(
        [call("search_health_documents", {"query": "prevent type 2 diabetes"}), finish(),
         call("query_diabetes_graph", {"condition": "prediabetes", "query_type": "screening_tests"}), finish()],
        final_text=final_json("answer [D1]"),
    )
    a = run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    b = run_agent("Which screening tests are linked to prediabetes?", thread_id, False)
    assert a["iterations"] == b["iterations"] == 2
    assert [r["tool"] for r in values_of(thread_id)["tool_results"]] == ["query_diabetes_graph"]


def test_final_prompt_knows_it_is_not_the_first_turn_so_no_repeated_greeting(use_llm, fake_tools, thread_id):
    decision, final = use_llm(
        [finish("greeting", "greeting"), call("search_health_documents", {"query": "prevent type 2 diabetes"}), finish()],
        final_text=final_json("Healthy eating helps [D1]."),
    )
    run_agent("Hello", thread_id, False)
    run_agent("How can type 2 diabetes be prevented?", thread_id, False)
    first = json.loads(final.calls[0][1].content)
    second = json.loads(final.calls[1][1].content)
    assert first["is_first_turn"] is True and first["request_kind"] == "greeting"
    assert second["is_first_turn"] is False and second["request_kind"] == "evidence_gathered"
    assert second["conversation_context"][0]["user"] == "Hello"


# --------------------------------------------------------------------------- bugs 3, 4, 5, 23
def test_unclear_phrase_is_not_accepted_as_a_greeting(use_llm, thread_id):
    """Bug 4: 'يارا السكري' was treated as a greeting. Now: rejected, re-prompted, and the user is asked to clarify."""
    decision, _ = use_llm(
        [finish("greeting", "greeting"), ask("ماذا تريد أن تعرف عن السكري؟")],
    )
    out = run_agent("يارا السكري", thread_id, False)
    assert out["status"] == "waiting_for_user" and out["iterations"] == 1
    assert "not purely a greeting" in decision.calls[1][-1].content


def test_greeting_plus_question_is_not_a_pure_greeting(use_llm, fake_tools, thread_id):
    use_llm([finish("greeting", "greeting"), call("search_health_documents", {"query": "what is diabetes"}), finish()],
            final_text=final_json("Diabetes is ... [D1]"))
    out = run_agent("Hello, what is diabetes?", thread_id, False)
    assert out["iterations"] == 2 and len(values_of(thread_id)["tool_results"]) == 1


def test_real_greetings_are_accepted_in_english_and_arabic(use_llm, thread_id):
    use_llm([finish("greeting", "greeting"), finish("greeting", "greeting"), finish("thanks", "thanks_or_closing")])
    assert run_agent("Hello", thread_id, False)["iterations"] == 1
    assert run_agent("السلام عليكم", thread_id, False)["iterations"] == 1
    assert run_agent("thanks a lot", thread_id, False)["iterations"] == 1


def test_single_vague_word_at_start_gets_a_clarifying_question(use_llm, fake_tools, thread_id):
    """Bug 3: 'السكر' alone produced a generic answer. A tool call for it is rejected and the user is asked."""
    decision, _ = use_llm(
        [call("search_health_documents", {"query": "sugar diabetes"}), ask("ماذا تريد أن تعرف عن السكر؟")],
    )
    out = run_agent("السكر", thread_id, False)
    assert out["status"] == "waiting_for_user" and values_of(thread_id)["tool_results"] == []
    assert "one or two words" in decision.calls[1][-1].content


def test_short_followup_is_allowed_when_the_conversation_has_context(use_llm, fake_tools, thread_id):
    use_llm(
        [call("search_health_documents", {"query": "symptoms of type 1 diabetes"}), finish(),
         call("search_health_documents", {"query": "symptoms of type 2 diabetes"}), finish()],
        final_text=final_json("ok [D1]"),
    )
    run_agent("What are the symptoms of type 1 diabetes?", thread_id, False)
    out = run_agent("Type 2?", thread_id, False)
    assert out["status"] == "finished" and out["iterations"] == 2


def test_prompt_handles_out_of_scope_unclear_and_vague_input():
    from agent.prompts import SYSTEM_PROMPT
    text = SYSTEM_PROMPT.lower()
    for needle in ["tell me about health", "never treat unclear text as a greeting", "a single topic word", "ask_user"]:
        assert needle in text


# --------------------------------------------------------------------------- bug 9 / 8
def test_duplicate_document_search_is_not_executed(use_llm, fake_tools, thread_id, log_lines):
    calls = {"n": 0}
    fake_tools["rag"] = lambda q, k=5: calls.__setitem__("n", calls["n"] + 1) or RAG_SYMPTOMS
    decision, _ = use_llm(
        [call("search_health_documents", {"query": "common symptoms of diabetes"}),
         call("search_health_documents", {"query": "diabetes common symptoms"}),  # same question, reordered words
         finish()],
        final_text=final_json("Symptoms ... [D1]"),
    )
    out = run_agent("What are the common symptoms of diabetes?", thread_id, False)
    assert calls["n"] == 1  # the second search never ran
    assert [l["action"] for l in log_lines()].count("search_health_documents") == 1
    assert out["iterations"] == 2 and "duplicates an earlier successful call" in decision.calls[2][-1].content


def test_a_different_part_of_the_request_is_not_treated_as_duplicate(use_llm, fake_tools, thread_id):
    calls = []
    fake_tools["rag"] = lambda q, k=5: calls.append(q) or RAG_OK
    use_llm(
        [call("search_health_documents", {"query": "type 1 diabetes causes"}),
         call("search_health_documents", {"query": "gestational diabetes causes"}), finish()],
        final_text=final_json("ok [D1]"),
    )
    run_agent("Compare the causes of type 1 and gestational diabetes", thread_id, False)
    assert len(calls) == 2


def test_duplicate_graph_call_is_blocked_but_other_condition_or_type_is_allowed(use_llm, fake_tools, thread_id):
    graph_calls = []
    fake_tools["graph"] = lambda c, t="overview": graph_calls.append((c, t)) or GRAPH_OK
    use_llm(
        [call("query_diabetes_graph", {"condition": "type 2 diabetes", "query_type": "symptoms"}),
         call("query_diabetes_graph", {"condition": "Type 2", "query_type": "symptoms"}),  # same entity, other spelling
         call("query_diabetes_graph", {"condition": "type 1 diabetes", "query_type": "symptoms"}),
         finish()],
        final_text=final_json("ok [G1]"),
    )
    out = run_agent("Show symptoms of type 2 and type 1 diabetes from the graph", thread_id, False)
    assert [c for c, _ in graph_calls] == ["type 2 diabetes", "type 1 diabetes"]
    assert out["iterations"] == 3


def test_relationship_lookup_uses_related_to_and_reports_a_definite_answer(fake_tools):
    from agent.tool_node import run_tool_safely

    fake_tools["graph"] = lambda c, t="overview": {
        "status": "ok", "condition": {"name": "Type 2 diabetes"}, "query_type": "overview", "count": 2,
        "results": [
            {"relationship": "HAS_RISK_FACTOR", "direction": "outgoing", "name": "Insulin resistance",
             "source_document": "CDC_T2D", "source_page": "2", "needs_verification": False},
            {"relationship": "HAS_SYMPTOM", "direction": "outgoing", "name": "Increased thirst",
             "source_document": "CDC_T2D", "source_page": "3", "needs_verification": False}]}
    hit = run_tool_safely("query_diabetes_graph", {"condition": "type 2 diabetes", "related_to": "insulin resistance"})
    assert hit["ok"] and hit["data"]["related_matches"] == [{"relation": "HAS_RISK_FACTOR", "other": "Insulin resistance"}]
    assert [r["matches_related_to"] for r in hit["data"]["relationships"]] == [True, False]
    miss = run_tool_safely("query_diabetes_graph", {"condition": "type 2 diabetes", "related_to": "prostate enlargement"})
    assert miss["data"]["related_matches"] == []


def test_condition_spellings_are_normalised_for_the_graph(fake_tools):
    from agent.tool_node import run_tool_safely

    seen = []
    fake_tools["graph"] = lambda c, t="overview": seen.append(c) or GRAPH_NO_DATA
    run_tool_safely("query_diabetes_graph", {"condition": "Type 2"})
    run_tool_safely("query_diabetes_graph", {"condition": "T1D"})
    run_tool_safely("query_diabetes_graph", {"condition": "gestational diabetes"})  # not verified -> unchanged
    assert seen == ["type 2 diabetes", "type 1 diabetes", "gestational diabetes"]


def test_graph_not_found_retries_with_the_original_spelling(fake_tools):
    from agent.tool_node import run_tool_safely

    seen = []

    def graph(c, t="overview"):
        seen.append(c)
        return {"status": "not_found", "results": [], "message": "x"} if c == "type 2 diabetes" else GRAPH_OK

    fake_tools["graph"] = graph
    env = run_tool_safely("query_diabetes_graph", {"condition": "Type 2"})
    assert seen == ["type 2 diabetes", "Type 2"] and env["data"]["status"] == "ok"


def test_prompt_prefers_graph_for_relationships_and_plans_parts():
    from agent.prompts import SYSTEM_PROMPT
    text = " ".join(SYSTEM_PROMPT.lower().split())
    for needle in ["use the graph first for any question that explicitly asks about relationships",
                   "related_to", "once per condition", "one search per type", "who vs cdc",
                   "never repeat the same tool", "fresh evidence"]:
        assert needle in text, needle
