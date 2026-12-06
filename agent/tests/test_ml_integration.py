"""Focused tests of the REAL ML integration: agent -> ml_adapter -> ml_service -> ml.predict -> full_features model.

Only the ML path is exercised (no RAG, Neo4j, Gemini or full agent run). Needs the trained files in ml/models.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("xgboost")
pytest.importorskip("sklearn")
pytest.importorskip("pandas")
joblib = pytest.importorskip("joblib")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if not (PROJECT_ROOT / "ml" / "models" / "full_features.joblib").exists():
    pytest.skip("ml/models/full_features.joblib is not installed", allow_module_level=True)

from agent import ml_adapter, ml_config, ml_service, ml_tool  # noqa: E402
from agent.tool_node import run_tool_safely  # noqa: E402
from ml import predict as ml_predict  # noqa: E402

# Rows taken from the sample of diabetes_prediction_dataset.csv (dataset label in the comment). Note: the model itself
# predicts 0 for the label-1 row (a false negative, recall is 0.78), so STRONG_POSITIVE is the synthetic positive case.
NEGATIVE = dict(age=28, gender="Male", hypertension=False, heart_disease=False, smoking_history="never",
                bmi=27.32, HbA1c_level=5.7, blood_glucose_level=158)  # label 0
SAMPLE_LABEL_1 = dict(age=44, gender="Female", hypertension=False, heart_disease=False, smoking_history="never",
                bmi=19.31, HbA1c_level=6.5, blood_glucose_level=200)  # label 1
STRONG_POSITIVE = dict(age=68, gender="Male", hypertension=True, heart_disease=True, smoking_history="former",
                       bmi=36.0, HbA1c_level=8.8, blood_glucose_level=280)  # synthetic


@pytest.fixture(autouse=True)
def default_ml_env(monkeypatch):
    for name in ("ML_TOOL_ENABLED", "ML_BACKEND", "ML_MODEL_PATH", "ML_PREPROCESSOR_PATH", "ML_SCHEMA_CONFIRMED",
                 "ML_MODEL_VERSION", "ML_LABEL_MAP", "ML_EXPERIMENT"):
        monkeypatch.delenv(name, raising=False)
    ml_service._CACHE.clear()


def _metadata(experiment="full_features"):
    return json.loads((PROJECT_ROOT / "ml" / "models" / f"{experiment}_metadata.json").read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- import + model/metadata selection
def test_agent_can_import_the_ml_prediction_functions():
    assert callable(ml_predict.predict_diabetes_risk) and callable(ml_predict.load_experiment)
    assert ml_service.MLPackageBackend.name == "ml_package"


def test_default_backend_and_experiment_are_ml_package_full_features():
    settings = ml_config.get_settings()
    assert settings.experiment == "full_features"
    assert isinstance(ml_service._select_backend(settings), ml_service.MLPackageBackend)
    st = ml_adapter.get_status()
    assert st.available and st.backend == "ml_package" and st.schema_confirmed


def test_full_features_model_and_metadata_are_the_ones_loaded():
    model_path, metadata_path = ml_predict.experiment_paths("full_features")
    assert model_path == PROJECT_ROOT / "ml" / "models" / "full_features.joblib"
    assert metadata_path == PROJECT_ROOT / "ml" / "models" / "full_features_metadata.json"
    assert "diabetes_xgboost" not in str(model_path)
    model, metadata = ml_predict.load_experiment("full_features")
    assert metadata["experiment"] == "full_features" and metadata == _metadata()
    assert hasattr(model, "predict_proba")


def test_agent_schema_matches_the_model_feature_columns():
    columns = _metadata()["feature_columns"]
    row = ml_config.to_model_row({f.name: 1 for f in ml_config.FEATURES})
    assert sorted(row) == sorted(columns)
    assert sorted(f.name for f in ml_config.FEATURES) == sorted(columns)


def test_unknown_experiment_is_reported_as_unavailable(monkeypatch):
    monkeypatch.setenv("ML_EXPERIMENT", "diabetes_xgboost")
    st = ml_adapter.get_status()
    assert not st.available and "Unknown experiment" in st.reason


# --------------------------------------------------------------------------- ml.predict directly
def test_ml_function_returns_probability_threshold_label_and_experiment():
    res = ml_predict.predict_diabetes_risk(ml_config.to_model_row(SAMPLE_LABEL_1))
    meta = _metadata()
    assert set(res) >= {"prediction", "prediction_label", "probability", "threshold", "experiment"}
    assert res["experiment"] == "full_features" and res["threshold"] == meta["threshold"]
    assert 0.0 <= res["probability"] <= 1.0


def test_probability_equals_the_models_own_predict_proba():
    import pandas as pd

    model, meta = ml_predict.load_experiment("full_features")
    row = ml_config.to_model_row(SAMPLE_LABEL_1)
    expected = float(model.predict_proba(pd.DataFrame([row])[meta["feature_columns"]])[0, 1])
    assert ml_predict.predict_diabetes_risk(row)["probability"] == pytest.approx(expected)


def test_prediction_label_follows_the_metadata_threshold():
    for person in (NEGATIVE, SAMPLE_LABEL_1, STRONG_POSITIVE):
        res = ml_predict.predict_diabetes_risk(ml_config.to_model_row(person))
        assert res["prediction"] == int(res["probability"] >= _metadata()["threshold"])
        assert res["prediction_label"] == ("Diabetes detected" if res["prediction"] else "No diabetes")


def test_threshold_really_comes_from_the_metadata(monkeypatch):
    """Move the metadata threshold just above / below the probability: the label must flip accordingly."""
    model, meta = ml_predict.load_experiment("full_features")
    row = ml_config.to_model_row(SAMPLE_LABEL_1)
    p = ml_predict.predict_diabetes_risk(row)["probability"]
    for threshold, expected in ((min(p + 1e-6, 1.0), 0), (max(p - 1e-6, 0.0), 1)):
        monkeypatch.setattr(ml_predict, "load_experiment", lambda experiment="full_features", t=threshold: (model, {**meta, "threshold": t}))
        res = ml_predict.predict_diabetes_risk(row)
        assert res["threshold"] == threshold and res["prediction"] == expected


def test_positive_and_negative_cases_are_both_handled():
    neg = ml_predict.predict_diabetes_risk(ml_config.to_model_row(NEGATIVE))
    pos = ml_predict.predict_diabetes_risk(ml_config.to_model_row(STRONG_POSITIVE))
    assert neg["prediction"] == 0 and neg["prediction_label"] == "No diabetes"
    assert pos["prediction"] == 1 and pos["prediction_label"] == "Diabetes detected"
    assert pos["probability"] > neg["probability"]


def test_ml_function_missing_feature_is_a_clear_error():
    row = ml_config.to_model_row(SAMPLE_LABEL_1)
    del row["HbA1c_level"]
    with pytest.raises(ValueError, match="Missing required feature columns: HbA1c_level"):
        ml_predict.predict_diabetes_risk(row)


# --------------------------------------------------------------------------- through the agent service / tool
def test_service_returns_structured_ok_result_for_a_positive_case():
    r = ml_service.predict(STRONG_POSITIVE)
    meta = _metadata()
    assert r.status == "ok" and r.model_version == "full_features"
    d = r.to_dict()
    assert d["prediction"] == 1 and d["threshold"] == meta["threshold"] and d["experiment"] == "full_features"
    assert d["probability"] == d["score"] >= meta["threshold"]
    assert "Higher" in d["risk_category"] and d["inputs_used"]["age"] == 68
    json.dumps(d)


def test_service_returns_structured_ok_result_for_a_negative_case():
    d = ml_service.predict(NEGATIVE).to_dict()
    assert d["status"] == "ok" and d["prediction"] == 0 and d["probability"] < d["threshold"]
    assert "Lower" in d["risk_category"]


def test_service_missing_features_are_reported_not_guessed():
    r = ml_service.predict({"age": 50, "bmi": 30})
    assert r.status == "missing_inputs" and "prediction" not in r.to_dict()
    names = [m["name"] for m in r.missing_inputs]
    assert names == ["gender", "hypertension", "heart_disease", "smoking_history", "HbA1c_level", "blood_glucose_level"]
    assert "HbA1c_level" in r.message


def test_service_invalid_values_are_rejected():
    for bad in ({"gender": "female"}, {"smoking_history": "Never"}, {"bmi": 500}, {"blood_glucose_level": -1}):
        r = ml_service.predict({**SAMPLE_LABEL_1, **bad})
        assert r.status == "invalid_input", bad


def test_agent_tool_envelope_is_compatible_with_the_existing_tool_interface():
    env = run_tool_safely("predict_diabetes_risk", SAMPLE_LABEL_1)
    assert env["ok"] is True and env["error"] is None and env["sources"] == []
    data = env["data"]
    assert data["status"] == "ok" and data["experiment"] == "full_features"
    assert {"prediction", "probability", "threshold", "risk_category", "score", "model_version"} <= set(data)
    json.dumps(env)
    partial = run_tool_safely("predict_diabetes_risk", {"age": 44})
    assert partial["ok"] and partial["data"]["status"] == "missing_inputs"
    bad = run_tool_safely("predict_diabetes_risk", {**SAMPLE_LABEL_1, "bmi": 5})
    assert not bad["ok"] and bad["error"]["code"] == "invalid_input"


def test_grounding_turns_the_result_into_ml_evidence():
    from agent import grounding

    env = run_tool_safely("predict_diabetes_risk", SAMPLE_LABEL_1)
    evidence = grounding.build_evidence([env])
    assert [e["type"] for e in evidence] == ["ml_model_result"] and evidence[0]["result"]["threshold"] == _metadata()["threshold"]


def test_prompt_status_lists_the_real_inputs():
    status = ml_tool.status_for_prompt()
    assert status["available"] and status["inputs"] == [f.name for f in ml_config.FEATURES]


def test_without_lab_features_option_does_not_require_lab_values(monkeypatch):
    monkeypatch.setenv("ML_EXPERIMENT", "without_lab_features")
    no_labs = {k: v for k, v in SAMPLE_LABEL_1.items() if k not in ("HbA1c_level", "blood_glucose_level")}
    d = ml_service.predict(no_labs).to_dict()
    assert d["status"] == "ok" and d["experiment"] == "without_lab_features"
    assert d["threshold"] == _metadata("without_lab_features")["threshold"]


# --------------------------------------------------------------------------- paths independent of the working directory
def test_model_files_resolve_from_another_working_directory(tmp_path):
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from agent import ml_adapter\n"
        "import ml.predict as p\n"
        "r = ml_adapter.predict_result(age=44, gender='Female', hypertension=False, heart_disease=False,"
        " smoking_history='never', bmi=19.31, HbA1c_level=6.5, blood_glucose_level=200).to_dict()\n"
        "print(r['status'], r['experiment'], p.experiment_paths('full_features')[0].name)\n"
    )
    out = subprocess.run([sys.executable, "-c", code, str(PROJECT_ROOT)], cwd=tmp_path, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-800:]
    assert out.stdout.split()[-3:] == ["ok", "full_features", "full_features.joblib"]


def test_ml_cli_still_works(tmp_path):
    import pandas as pd

    src = tmp_path / "in.csv"
    pd.DataFrame([{**SAMPLE_LABEL_1, "hypertension": 0, "heart_disease": 0}]).to_csv(src, index=False)
    out_csv = tmp_path / "out.csv"
    out = subprocess.run([sys.executable, "-m", "ml.predict", "--input", str(src), "--output", str(out_csv)],
                         cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-800:]
    assert "Experiment: full_features" in out.stdout and f"{_metadata()['threshold']:.6f}" in out.stdout
    result = pd.read_csv(out_csv)
    assert {"diabetes_probability", "diabetes_prediction", "prediction_label"} <= set(result.columns)
