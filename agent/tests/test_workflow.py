"""Workflow-level tests: logging of guard decisions, tool descriptions, CLI session behaviour through the real graph."""
from __future__ import annotations

import json

from langchain_core.messages import HumanMessage

from agent import tools
from agent.cli import main
from agent.graph import run_agent

from .conftest import RAG_SYMPTOMS, call, final_json, finish


def test_rejected_decisions_are_recorded_in_the_log_reason(use_llm, fake_tools, thread_id, log_lines):
    fake_tools["rag"] = lambda q, k=5: RAG_SYMPTOMS
    use_llm([finish("done", "evidence_gathered"), call("search_health_documents", {"query": "symptoms of diabetes"}), finish()],
            final_text=final_json("ok [D1]"))
    run_agent("What are the symptoms of diabetes?", thread_id, False)
    lines = log_lines()
    assert [l["iteration"] for l in lines] == [1, 2]  # the rejected finish did not create or consume an iteration
    final_line = lines[-1]
    assert final_line["action"] == "finish" and "evidence_gathered" in final_line["reason"]
    # the tool line is iteration 1; the guard's note is visible on the decision that was replaced
    assert lines[0]["action"] == "search_health_documents"


def test_guard_note_is_logged_when_the_fallback_question_replaces_two_bad_decisions(use_llm, thread_id, log_lines):
    use_llm([finish("a", "evidence_gathered"), finish("b", "evidence_gathered")])
    run_agent("What are the symptoms of diabetes?", thread_id, False)
    rec = log_lines()[0]
    assert rec["action"] == "ask_user" and "rejected: no_retrieval" in rec["reason"] and "replaced by ask_user" in rec["reason"]


def test_every_iteration_is_logged_with_contract_fields(use_llm, fake_tools, thread_id, log_lines):
    use_llm([call("search_health_documents", {"query": "prevent type 2 diabetes"}),
             call("query_diabetes_graph", {"condition": "prediabetes", "query_type": "screening_tests"}), finish()],
            final_text=final_json("ok [D1][G1]"))
    out = run_agent("How can type 2 diabetes be prevented and which tests apply to prediabetes?", thread_id, False)
    lines = log_lines()
    assert len(lines) == out["iterations"] == 3
    assert [l["iteration"] for l in lines] == [1, 2, 3]
    assert lines[0]["tool_input"]["query"] == "prevent type 2 diabetes" and lines[0]["tool_output"]["ok"] is True


def test_tool_descriptions_do_not_claim_document_organizations():
    """The old RAG tool description promised 'WHO, CDC, NIDDK' - that invited unverified attribution (bug 19)."""
    for spec in tools.TOOL_REGISTRY.values():
        for org in ("WHO", "CDC", "NIDDK", "ADA"):
            assert org not in spec.description


def test_max_iterations_constant_is_defined_once():
    import pathlib, re
    root = pathlib.Path(__file__).resolve().parents[1]
    hits = [p.name for p in root.glob("*.py") if re.search(r"^MAX_ITERATIONS\s*=", p.read_text(encoding="utf-8"), re.M)]
    assert hits == ["state.py"]


def _session(inputs):
    it = iter(inputs)
    printed = []
    import builtins
    main(input_fn=lambda _p: next(it))
    return printed


def test_cli_session_through_real_graph_keeps_context_and_new_resets_it(use_llm, fake_tools, capsys):
    captured = []

    def grab(messages):
        captured.append([m.content for m in messages if isinstance(m, HumanMessage)])
        return call("search_health_documents", {"query": "prevent type 2 diabetes"})

    use_llm([grab, finish(), grab, finish(), grab, finish()], final_text=final_json("answer [D1]"))
    _session(["How can type 2 diabetes be prevented?", "What are its risk factors?", "/new", "How can type 2 diabetes be prevented?", "exit"])
    out = capsys.readouterr().out
    assert captured[0] == ["How can type 2 diabetes be prevented?"]
    assert captured[1] == ["How can type 2 diabetes be prevented?", "What are its risk factors?"]  # same session: context kept
    assert captured[2] == ["How can type 2 diabetes be prevented?"]  # after /new: nothing carried over
    assert out.count("Diabetes Knowledge Assistant") == 1  # the banner/greeting is shown once, not per question
    assert "Started a new conversation." in out
