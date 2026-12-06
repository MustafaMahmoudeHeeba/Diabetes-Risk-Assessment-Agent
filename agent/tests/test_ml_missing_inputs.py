"""Missing-input handling for the ML tool: the tool is never called with incomplete inputs; collected values persist.

Runs the real graph with a scripted LLM and the real `full_features` model (needs ml/models in the project root).
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("xgboost")
pytest.importorskip("sklearn")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not (PROJECT_ROOT / "ml" / "models" / "full_features.joblib").exists():
    pytest.skip("ml/models/full_features.joblib is not installed", allow_module_level=True)

from agent import ml_inputs, ml_service  # noqa: E402
from agent.graph import get_graph, run_agent  # noqa: E402
from ml import predict as ml_predict  # noqa: E402

from .conftest import ask, call, final_json, finish  # noqa: E402

TOOL = "predict_diabetes_risk"
FULL_MODEL_FEATURES = ["age", "gender", "hypertension", "heart_disease", "smoking_history", "bmi", "HbA1c_level", "blood_glucose_level"]


@pytest.fixture(autouse=True)
def real_ml(monkeypatch):
    for name in ("ML_TOOL_ENABLED", "ML_BACKEND", "ML_MODEL_PATH", "ML_PREPROCESSOR_PATH", "ML_SCHEMA_CONFIRMED",
                 "ML_MODEL_VERSION", "ML_LABEL_MAP", "ML_EXPERIMENT"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def ml_calls(monkeypatch):
    """Records every call that reaches the real ML prediction function."""
    seen = []
    real = ml_predict.predict_diabetes_risk

    def spy(inputs, experiment="full_features"):
        seen.append({"inputs": dict(inputs), "experiment": experiment})
        return real(inputs, experiment)

    monkeypatch.setattr(ml_predict, "predict_diabetes_risk", spy)
    return seen


def state_of(thread_id):
    return get_graph().get_state({"configurable": {"thread_id": thread_id}}).values


def ml_envelopes(thread_id):
    return [e for e in state_of(thread_id).get("tool_results", []) if e.get("tool") == TOOL]


def asked_about(question, *names):
    """True for each name whose question label is mentioned (English labels)."""
    return [n for n in names if n.lower() in question.lower()]


# --------------------------------------------------------------------------- unit level (the gate)
def test_gate_computes_bmi_from_weight_and_height():
    r = ml_inputs.gate({"weight_kg": 120, "height_cm": 180}, {}, ml_service.active_features())
    assert r.stored["bmi"] == pytest.approx(37.04, abs=0.005) and not r.ready
    assert "bmi_or_weight_height" not in r.missing and "bmi" not in r.missing
    assert r.missing == ["age", "gender", "hypertension", "heart_disease", "smoking_history", "HbA1c_level", "blood_glucose_level"]


def test_gate_asks_only_for_the_missing_half_of_weight_and_height():
    r = ml_inputs.gate({"weight_kg": 120}, {}, ml_service.active_features())
    assert "height_cm" in r.missing and "weight_kg" not in r.missing and "bmi" not in r.stored


def test_gate_nothing_is_invented_for_absent_values():
    r = ml_inputs.gate({}, {}, ml_service.active_features())
    assert r.stored == {} and r.model_args is None and r.missing[0] == "age" and "bmi_or_weight_height" in r.missing


def test_gate_ready_when_complete_and_helpers_are_removed():
    first = ml_inputs.gate({"weight_kg": 120, "height_cm": 180, "age": 21, "gender": "male"}, {}, ml_service.active_features())
    last = ml_inputs.gate(
        {"smoking_history": "never", "hypertension": 0, "heart_disease": 0, "HbA1c_level": 5.2, "blood_glucose_level": 95},
        first.stored, ml_service.active_features())
    assert last.ready and sorted(last.model_args) == sorted(FULL_MODEL_FEATURES)
    assert last.model_args["gender"] == "Male" and last.model_args["hypertension"] is False and last.model_args["bmi"] == 37.04


# --------------------------------------------------------------------------- A, B, C: the conversation from the bug report
def test_arabic_conversation_collects_values_and_calls_ml_exactly_once(use_llm, thread_id, ml_calls):
    ml_status_final = "هذا تقدير تعليمي وليس تشخيصاً [M1]."
    decision, final = use_llm(
        [
            ask("هل تريد تقدير احتمال إصابتك بالسكر؟"),                                   # turn 1
            call(TOOL, {}),                                                               # turn 2 ("نعم"): nothing given yet
            call(TOOL, {"weight_kg": 120, "height_cm": 180}),                             # turn 3 (A)
            call(TOOL, {"age": 21, "gender": "Male"}),                                    # turn 4 (B)
            call(TOOL, {"smoking_history": "never", "hypertension": False, "heart_disease": False,
                        "HbA1c_level": 5.2, "blood_glucose_level": 95}),                  # turn 5 (C)
            finish(),
        ],
        final_text=final_json(ml_status_final),
    )
    out = run_agent("هل انا معرض للاصابه بالسكر", thread_id, False)
    assert out["status"] == "waiting_for_user" and ml_calls == []

    out = run_agent("نعم", thread_id, True)  # LLM calls the tool with nothing -> asks for everything, tool not run
    assert out["status"] == "waiting_for_user" and ml_calls == [] and ml_envelopes(thread_id) == []
    assert "العمر" in out["message"] and "HbA1c" in out["message"] and "مؤشر كتلة الجسم" in out["message"]

    # A: weight + height -> BMI computed, remaining inputs asked, ML not called
    out = run_agent("وزني 120 طولي 180", thread_id, True)
    assert out["status"] == "waiting_for_user" and ml_calls == [] and ml_envelopes(thread_id) == []
    stored = state_of(thread_id)["ml_inputs"]
    assert stored["bmi"] == pytest.approx(37.04, abs=0.005) and stored["weight_kg"] == 120 and stored["height_cm"] == 180
    assert "العمر" in out["message"] and "الوزن" not in out["message"] and "الطول" not in out["message"]
    assert "bmi=37.04" in out["message"]  # what was collected is shown back

    # B: age + gender -> earlier values preserved, only the rest is asked, ML not called
    out = run_agent("العمر 21 سنه النوع ذكر", thread_id, True)
    assert out["status"] == "waiting_for_user" and ml_calls == []
    stored = state_of(thread_id)["ml_inputs"]
    assert stored["age"] == 21 and stored["gender"] == "Male" and stored["bmi"] == pytest.approx(37.04, abs=0.005)
    assert "العمر" not in out["message"].split("تم تسجيل")[0] and "النوع" not in out["message"].split("تم تسجيل")[0]
    assert "HbA1c" in out["message"] and "ضغط الدم" in out["message"] and "التدخين" in out["message"]

    # C: the rest arrives -> ML called exactly once with all collected values, no further question
    out = run_agent("لا أدخن، لا ضغط، لا قلب، السكر التراكمي 5.2 والجلوكوز 95", thread_id, True)
    assert out["status"] == "finished" and "[1] ML risk model" in out["message"]
    assert len(ml_calls) == 1 and ml_calls[0]["experiment"] == "full_features"
    assert ml_calls[0]["inputs"] == {"age": 21.0, "gender": "Male", "hypertension": 0, "heart_disease": 0,
                                     "smoking_history": "never", "bmi": 37.04, "HbA1c_level": 5.2, "blood_glucose_level": 95.0}
    envs = ml_envelopes(thread_id)
    assert len(envs) == 1 and envs[0]["ok"] and envs[0]["data"]["status"] == "ok"
    assert envs[0]["data"]["threshold"] == pytest.approx(0.5969638824462891) and "prediction" in envs[0]["data"]
    assert out["limit_reached"] is False and out["iterations"] <= 5  # the limit is unchanged (5) and not hit
    assert not decision.script  # every scripted decision was used, none was spent on a missing-input tool call


# --------------------------------------------------------------------------- D: direct BMI
def test_direct_bmi_is_accepted_without_weight_and_height(use_llm, thread_id, ml_calls):
    use_llm([call(TOOL, {"bmi": 31.5, "age": 40}), finish()], final_text=final_json("ok"))
    out = run_agent("My BMI is 31.5 and I am 40, estimate my risk", thread_id, False)
    assert out["status"] == "waiting_for_user" and ml_calls == []
    assert "weight" not in out["message"].lower() and "BMI, or" not in out["message"]
    assert state_of(thread_id)["ml_inputs"]["bmi"] == 31.5


def test_direct_bmi_completes_an_assessment(use_llm, thread_id, ml_calls):
    use_llm([call(TOOL, {"bmi": 31.5, "age": 40, "gender": "Female", "hypertension": False, "heart_disease": False,
                         "smoking_history": "former", "HbA1c_level": 6.1, "blood_glucose_level": 130}), finish()],
            final_text=final_json("Estimate [M1]."))
    out = run_agent("estimate my risk: BMI 31.5, 40, female, no HTN, no heart disease, former smoker, HbA1c 6.1, glucose 130",
                    thread_id, False)
    assert out["status"] == "finished" and len(ml_calls) == 1 and ml_calls[0]["inputs"]["bmi"] == 31.5


# --------------------------------------------------------------------------- E: without_lab_features
def test_without_lab_experiment_does_not_ask_for_lab_values(use_llm, thread_id, ml_calls, monkeypatch):
    monkeypatch.setenv("ML_EXPERIMENT", "without_lab_features")
    use_llm([call(TOOL, {"weight_kg": 80, "height_cm": 175, "age": 30}), finish()], final_text=final_json("ok"))
    out = run_agent("estimate my risk, I weigh 80 kg, 175 cm, 30 years", thread_id, False)
    assert out["status"] == "waiting_for_user" and ml_calls == []
    assert "HbA1c" not in out["message"].split("Already noted")[0] and "glucose" not in out["message"].split("Already noted")[0]
    assert "gender" in out["message"] and "hypertension" in out["message"] and "smoking" in out["message"]


def test_without_lab_experiment_runs_once_complete(use_llm, thread_id, ml_calls, monkeypatch):
    monkeypatch.setenv("ML_EXPERIMENT", "without_lab_features")
    use_llm([call(TOOL, {"bmi": 27.0, "age": 30, "gender": "Male", "hypertension": False, "heart_disease": False,
                         "smoking_history": "never"}), finish()], final_text=final_json("Estimate [M1]."))
    out = run_agent("estimate my risk", thread_id, False)
    assert out["status"] == "finished" and len(ml_calls) == 1 and ml_calls[0]["experiment"] == "without_lab_features"
    assert "HbA1c_level" not in ml_calls[0]["inputs"] and "blood_glucose_level" not in ml_calls[0]["inputs"]


# --------------------------------------------------------------------------- F: nothing invented
def test_missing_values_never_reach_ml_and_no_defaults_are_added(use_llm, thread_id, ml_calls):
    use_llm([call(TOOL, {"age": 50}), call(TOOL, {"age": 50}), finish()], final_text=final_json("ok"))
    out = run_agent("estimate my risk, I am 50", thread_id, False)
    assert out["status"] == "waiting_for_user" and ml_calls == []
    assert state_of(thread_id)["ml_inputs"] == {"age": 50.0}  # exactly what the user gave: no zeros, no defaults
    out = run_agent("50 again", thread_id, True)
    assert ml_calls == [] and state_of(thread_id)["ml_inputs"] == {"age": 50.0}


def test_absent_binary_values_are_not_treated_as_zero():
    r = ml_inputs.gate({"age": 50, "gender": "Male", "bmi": 25, "HbA1c_level": 5, "blood_glucose_level": 90,
                        "smoking_history": "never"}, {}, ml_service.active_features())
    assert not r.ready and r.missing == ["hypertension", "heart_disease"] and "hypertension" not in r.stored


# --------------------------------------------------------------------------- G: invalid input
def test_invalid_values_are_asked_again_and_valid_ones_are_kept(use_llm, thread_id, ml_calls):
    use_llm([call(TOOL, {"weight_kg": 120, "height_cm": 180, "gender": "robot", "age": 500}), finish()],
            final_text=final_json("ok"))
    out = run_agent("estimate my risk: 120 kg, 180 cm, robot, age 500", thread_id, False)
    assert out["status"] == "waiting_for_user" and ml_calls == []
    assert "invalid" in out["message"] and "gender" in out["message"] and "age" in out["message"]
    stored = state_of(thread_id)["ml_inputs"]
    assert stored == {"weight_kg": 120.0, "height_cm": 180.0, "bmi": 37.04} or (
        stored["bmi"] == pytest.approx(37.04, abs=0.005) and "gender" not in stored and "age" not in stored)


def test_a_complete_set_with_one_invalid_new_value_still_asks_for_a_correction(use_llm, thread_id, ml_calls):
    complete = {"age": 40, "gender": "Female", "hypertension": False, "heart_disease": False, "smoking_history": "never",
                "bmi": 25.0, "HbA1c_level": 5.0, "blood_glucose_level": 100}
    use_llm([call(TOOL, {**complete, "smoking_history": "sometimes"}), finish()], final_text=final_json("ok"))
    out = run_agent("estimate my risk (all values)", thread_id, False)
    assert out["status"] == "waiting_for_user" and ml_calls == []
    stored = state_of(thread_id)["ml_inputs"]
    assert "smoking_history" not in stored and stored["age"] == 40.0 and stored["bmi"] == 25.0  # valid values kept


def test_invalid_value_does_not_overwrite_an_earlier_valid_one():
    feats = ml_service.active_features()
    first = ml_inputs.gate({"age": 40}, {}, feats)
    second = ml_inputs.gate({"age": -3, "gender": "male"}, first.stored, feats)
    assert second.stored["age"] == 40.0 and second.stored["gender"] == "Male" and second.errors


def test_implausible_weight_height_combination_is_rejected():
    r = ml_inputs.gate({"weight_kg": 500, "height_cm": 50}, {}, ml_service.active_features())
    assert r.errors and "bmi" not in r.stored and "weight_kg" not in r.stored


# --------------------------------------------------------------------------- existing behaviour that must stay
def test_complete_single_request_still_runs_once_and_finishes(use_llm, thread_id, ml_calls):
    full = {"age": 44, "gender": "Female", "hypertension": False, "heart_disease": False, "smoking_history": "never",
            "bmi": 19.31, "HbA1c_level": 6.5, "blood_glucose_level": 200}
    use_llm([call(TOOL, full), finish()], final_text=final_json("Estimate [M1]."))
    out = run_agent("estimate my risk with all my values", thread_id, False)
    assert out["status"] == "finished" and out["iterations"] == 2 and len(ml_calls) == 1


def test_a_repeated_identical_call_after_success_is_not_run_again(use_llm, thread_id, ml_calls):
    full = {"age": 44, "gender": "Female", "hypertension": False, "heart_disease": False, "smoking_history": "never",
            "bmi": 19.31, "HbA1c_level": 6.5, "blood_glucose_level": 200}
    use_llm([call(TOOL, full), call(TOOL, {}), finish()], final_text=final_json("Estimate [M1]."), allow_exhaust=True)
    out = run_agent("estimate my risk with all my values", thread_id, False)
    assert out["status"] == "finished" and len(ml_calls) == 1


def test_a_new_request_starts_with_empty_collected_values(use_llm, thread_id, ml_calls):
    use_llm([call(TOOL, {"age": 50}), finish("greeting", "greeting")], final_text=final_json("Hello"), allow_exhaust=True)
    run_agent("estimate my risk, I am 50", thread_id, False)
    assert state_of(thread_id)["ml_inputs"] == {"age": 50.0}
    run_agent("hello", thread_id, False)  # new request (not a reply)
    assert state_of(thread_id)["ml_inputs"] == {}


def test_direct_tool_call_with_weight_and_height_computes_bmi(ml_calls):
    from agent.tool_node import run_tool_safely

    env = run_tool_safely(TOOL, {"age": 21, "gender": "Male", "hypertension": False, "heart_disease": False,
                                 "smoking_history": "never", "weight_kg": 120, "height_cm": 180,
                                 "HbA1c_level": 5.2, "blood_glucose_level": 95})
    assert env["ok"] and env["data"]["status"] == "ok" and ml_calls[0]["inputs"]["bmi"] == 37.04
    assert "weight_kg" not in ml_calls[0]["inputs"]
    json.dumps(env)
