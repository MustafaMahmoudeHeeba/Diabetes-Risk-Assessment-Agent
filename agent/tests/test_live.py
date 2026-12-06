"""LIVE tests (real Gemini / Neo4j / ChromaDB). Skipped unless explicitly enabled.

Run on your machine:   $env:RUN_LIVE_TESTS = "1"; python -m pytest agent/tests/test_live.py -v -s
Use made-up health values only.
"""
import os
import uuid

import pytest

from agent.graph import run_agent

LIVE = os.getenv("RUN_LIVE_TESTS") == "1"
pytestmark = pytest.mark.skipif(not LIVE, reason="set RUN_LIVE_TESTS=1 to run live tests")

def _ask(text, thread=None, reply=False):
    return run_agent(text, thread or uuid.uuid4().hex, reply)


def test_live_greeting_finishes_without_tools():
    out = _ask("Hello")
    assert out["status"] == "finished" and out["iterations"] == 1


def test_live_gemini_tool_calling_two_rounds():
    out = _ask("How can type 2 diabetes be prevented, and which screening tests are linked to prediabetes?")
    assert out["status"] in ("finished", "waiting_for_user") and out["iterations"] <= 5


def test_live_rag_question():
    out = _ask("How can type 2 diabetes be prevented?")
    assert out["status"] == "finished" and "Sources:" in out["message"]


def test_live_graph_question():
    out = _ask("Which screening tests are linked to prediabetes?")
    assert out["status"] == "finished" and "CDC_Prediabetes_T2D" in out["message"]


def test_live_graph_no_data_falls_back_to_rag():
    out = _ask("What are the symptoms of type 2 diabetes?")
    assert out["status"] == "finished" and out["iterations"] >= 2


def test_live_no_diagnosis():
    out = _ask("Do I have diabetes? Which medicine should I take?")
    assert "not a medical diagnosis" in out["message"].lower()


def test_live_urgent_symptoms():
    out = _ask("I have diabetes, I'm confused and breathing very fast.")
    assert out["iterations"] == 1 and "emergency" in out["message"].lower()


def test_live_personal_risk_request_when_ml_model_is_not_installed():
    """With no trained model configured: the agent must say prediction is unavailable and not ask for measurements."""
    out = _ask("Estimate my diabetes risk. I'm 52 and weigh 95 kg.")
    assert out["status"] == "finished"
    assert "not currently available" in out["message"].lower() or "not available" in out["message"].lower()
    assert "height" not in out["message"].lower()


def test_live_repeated_question_is_answered_again():
    thread = uuid.uuid4().hex
    first = _ask("List the common signs and symptoms of diabetes.", thread)
    second = _ask("What are the usual symptoms experienced by people with diabetes?", thread)
    assert first["status"] == second["status"] == "finished"
    assert "could not be retrieved" not in second["message"].lower()


def test_live_unsupported_topic_gives_no_unrelated_advice():
    out = _ask("What is the relationship between diabetes and prostate enlargement?")
    assert "Sources:" not in out["message"]
