from __future__ import annotations

import json
import sys
import types

import pytest

from agent import ml_adapter, ml_config, ml_service, ml_tool
from agent.ml_schema import FeatureSpec, build_input_model, describe_missing, validate_inputs
from agent.tool_node import run_tool_safely

from .conftest import ask, call, final_json, finish

sklearn = pytest.importorskip("sklearn")
joblib = pytest.importorskip("joblib")
pytest.importorskip("pandas")

TOY_FEATURES = (
    FeatureSpec("a", "float", "First number", min=0, max=100, unit="units"),
    FeatureSpec("b", "int", "Second number", min=0, max=10),
    FeatureSpec("flag", "bool", "A yes/no value"),
    FeatureSpec("kind", "category", "A choice", choices=("x", "y")),
    FeatureSpec("note", "float", "Optional number", required=False, min=0, max=5),
)


@pytest.fixture(autouse=True)
def clean_ml_env(monkeypatch):
    for name in ("ML_TOOL_ENABLED", "ML_BACKEND", "ML_MODEL_PATH", "ML_PREPROCESSOR_PATH", "ML_SCHEMA_CONFIRMED",
                 "ML_MODEL_VERSION", "ML_LABEL_MAP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ML_MODEL_PATH", "/nonexistent/none.joblib")  # default: no model installed
    ml_service._CACHE.clear()


@pytest.fixture
def toy_model(tmp_path, monkeypatch):
    """Train + save a toy 3-column model, configure the project to use it (columns: a, b, flag)."""
    from sklearn.linear_model import LogisticRegression

    X = [[0, 0, 0], [1, 1, 0], [2, 1, 0], [3, 2, 1], [8, 8, 1], [9, 9, 1], [10, 9, 1], [9, 10, 0]]
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    import pandas as pd

    model = LogisticRegression().fit(pd.DataFrame(X, columns=["a", "b", "flag"]), y)
    path = tmp_path / "toy.joblib"
    joblib.dump(model, path)
    monkeypatch.setenv("ML_MODEL_PATH", str(path))
    monkeypatch.setenv("ML_SCHEMA_CONFIRMED", "1")
    monkeypatch.setenv("ML_MODEL_VERSION", "toy-0")
    monkeypatch.setattr(ml_config, "FEATURES", TOY_FEATURES)
    monkeypatch.setattr(ml_config, "to_model_row", lambda i: {"a": i["a"], "b": i["b"], "flag": int(i["flag"])})
    return path


GOOD = {"a": 9.0, "b": 9, "flag": True, "kind": "x"}


# --------------------------------------------------------------------------- schema + validation
def test_input_model_is_built_from_the_feature_list():
    model = build_input_model(TOY_FEATURES)
    assert list(model.model_fields) == ["a", "b", "flag", "kind", "note"]
    assert model().a is None  # every field optional at schema level


def test_validation_reports_missing_invalid_and_unexpected():
    ok = validate_inputs(GOOD, TOY_FEATURES)
    assert ok.clean["a"] == 9.0 and ok.missing == [] and ok.errors == []
    assert validate_inputs({"a": 1.0}, TOY_FEATURES).missing == ["b", "flag", "kind"]  # 'note' is optional
    bad = validate_inputs({**GOOD, "a": 500}, TOY_FEATURES)
    assert bad.errors and "a:" in bad.errors[0]
    assert validate_inputs({**GOOD, "kind": "z"}, TOY_FEATURES).errors
    assert "Unexpected" in validate_inputs({**GOOD, "cypher": "x"}, TOY_FEATURES).errors[0]
    assert validate_inputs({"a": None, "b": ""}, TOY_FEATURES).missing[:2] == ["a", "b"]


def test_describe_missing_gives_units_choices_and_ranges():
    d = describe_missing(TOY_FEATURES, ["a", "kind"])
    assert d[0]["unit"] == "units" and d[0]["allowed_range"] == [0, 100] and d[1]["choices"] == ["x", "y"]


def test_verified_feature_schema_needs_no_extra_confirmation_but_a_draft_one_does(monkeypatch):
    assert ml_config.SCHEMA_IS_DRAFT is False
    assert ml_config.get_settings().schema_confirmed is True
    monkeypatch.setattr(ml_config, "SCHEMA_IS_DRAFT", True)
    assert ml_config.get_settings().schema_confirmed is False
    monkeypatch.setenv("ML_SCHEMA_CONFIRMED", "1")
    assert ml_config.get_settings().schema_confirmed is True


# --------------------------------------------------------------------------- availability
def test_status_unavailable_without_model_file():
    st = ml_adapter.get_status()
    assert st.available is False and "no trained model file" in st.reason


def test_status_unavailable_when_switched_off(toy_model, monkeypatch):
    monkeypatch.setenv("ML_TOOL_ENABLED", "0")
    assert not ml_adapter.get_status().available and "switched off" in ml_adapter.get_status().reason


def test_status_unavailable_until_schema_is_confirmed(toy_model, monkeypatch):
    monkeypatch.delenv("ML_SCHEMA_CONFIRMED")
    monkeypatch.setattr(ml_config, "SCHEMA_IS_DRAFT", True)
    st = ml_adapter.get_status()
    assert not st.available and "ML_SCHEMA_CONFIRMED=1" in st.reason


def test_status_unavailable_for_corrupt_model_file(tmp_path, monkeypatch):
    bad = tmp_path / "broken.joblib"
    bad.write_bytes(b"not a model")
    monkeypatch.setenv("ML_MODEL_PATH", str(bad))
    monkeypatch.setenv("ML_SCHEMA_CONFIRMED", "1")
    st = ml_adapter.get_status()
    assert not st.available and "could not load" in st.reason


def test_status_unknown_backend(monkeypatch):
    monkeypatch.setenv("ML_BACKEND", "magic")
    assert "unknown ML_BACKEND" in ml_adapter.get_status().reason


def test_status_available_with_model_and_confirmed_schema(toy_model):
    st = ml_adapter.get_status()
    assert st.available and st.backend == "joblib" and st.model_version == "toy-0"


# --------------------------------------------------------------------------- prediction
def test_unavailable_prediction_has_no_category_and_is_checked_before_inputs():
    r = ml_service.predict({})  # no inputs at all: availability is reported first, no data is requested
    assert r.status == "unavailable" and r.risk_category is None and r.score is None and r.missing_inputs == []
    assert "not currently available" in r.message


def test_prediction_with_toy_model(toy_model, monkeypatch):
    monkeypatch.setattr(ml_config, "POSITIVE_CLASS", "1")
    monkeypatch.setenv("ML_LABEL_MAP", json.dumps({"0": "Lower", "1": "Higher"}))
    high = ml_service.predict(GOOD)
    assert high.status == "ok" and high.risk_category == "Higher" and high.model_version == "toy-0"
    assert 0.5 < high.score <= 1 and set(high.class_probabilities) == {"0", "1"}
    assert high.inputs_used["a"] == 9.0
    low = ml_service.predict({"a": 0.0, "b": 0, "flag": False, "kind": "y"})
    assert low.risk_category == "Lower" and low.score < 0.5


def test_probability_thresholds_are_used_only_when_configured(toy_model, monkeypatch):
    monkeypatch.setattr(ml_config, "POSITIVE_CLASS", "1")
    monkeypatch.setattr(ml_config, "RISK_THRESHOLDS", ((0.33, "Low"), (0.66, "Moderate"), (1.01, "High")))
    assert ml_service.predict(GOOD).risk_category == "High"
    assert ml_service.predict({"a": 0.0, "b": 0, "flag": False, "kind": "y"}).risk_category == "Low"


def test_missing_inputs_are_described_not_guessed(toy_model):
    r = ml_service.predict({"a": 5.0})
    assert r.status == "missing_inputs" and r.risk_category is None
    assert [m["name"] for m in r.missing_inputs] == ["b", "flag", "kind"]


def test_invalid_input_is_reported(toy_model):
    r = ml_service.predict({**GOOD, "a": 1000})
    assert r.status == "invalid_input" and r.risk_category is None and "a:" in r.errors[0]


def test_model_failure_becomes_structured_error(toy_model, monkeypatch):
    monkeypatch.setattr(ml_config, "to_model_row", lambda i: {"wrong_column": 1})  # model expects a, b, flag
    r = ml_service.predict(GOOD)
    assert r.status == "error" and r.risk_category is None and "could not produce" in r.message


def test_separate_preprocessor_is_applied(tmp_path, monkeypatch):
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X = pd.DataFrame([[0, 0, 0], [1, 1, 0], [2, 1, 0], [3, 2, 1], [8, 8, 1], [9, 9, 1], [10, 9, 1], [9, 10, 0]],
                     columns=["a", "b", "flag"])
    y = [0, 0, 0, 0, 1, 1, 1, 1]
    scaler = StandardScaler().fit(X)
    model = LogisticRegression().fit(scaler.transform(X), y)
    joblib.dump(model, tmp_path / "m.joblib")
    joblib.dump(scaler, tmp_path / "pre.joblib")
    monkeypatch.setenv("ML_MODEL_PATH", str(tmp_path / "m.joblib"))
    monkeypatch.setenv("ML_PREPROCESSOR_PATH", str(tmp_path / "pre.joblib"))
    monkeypatch.setenv("ML_SCHEMA_CONFIRMED", "1")
    monkeypatch.setattr(ml_config, "FEATURES", TOY_FEATURES)
    monkeypatch.setattr(ml_config, "to_model_row", lambda i: {"a": i["a"], "b": i["b"], "flag": int(i["flag"])})
    r = ml_service.predict(GOOD)
    assert r.status == "ok" and r.risk_category == "1"  # no label map: the model's own label


def test_missing_preprocessor_file_makes_tool_unavailable(toy_model, monkeypatch):
    monkeypatch.setenv("ML_PREPROCESSOR_PATH", "/nonexistent/pre.joblib")
    assert "preprocessor file not found" in ml_adapter.get_status().reason


def test_legacy_adapter_api_raises_unavailable_error():
    with pytest.raises(ml_adapter.MLUnavailableError):
        ml_adapter.predict(a=1.0)


def test_legacy_adapter_api_returns_dict_when_ready(toy_model):
    assert ml_adapter.predict(**GOOD)["risk_category"] in ("0", "1")


# --------------------------------------------------------------------------- project_module backend
@pytest.fixture
def fake_ml_package(monkeypatch):
    def install(func):
        pkg = types.ModuleType("ml")
        pkg.__path__ = []  # mark as package
        mod = types.ModuleType("ml.predict")
        mod.predict_diabetes_risk = func
        monkeypatch.setitem(sys.modules, "ml", pkg)
        monkeypatch.setitem(sys.modules, "ml.predict", mod)
        monkeypatch.setenv("ML_BACKEND", "project_module")
        monkeypatch.setenv("ML_SCHEMA_CONFIRMED", "1")
        monkeypatch.setattr(ml_config, "FEATURES", TOY_FEATURES)
    return install


def test_project_module_stub_means_unavailable_not_a_crash(fake_ml_package):
    def stub(**kwargs):
        raise NotImplementedError("not implemented yet")
    fake_ml_package(stub)
    r = ml_service.predict(GOOD)
    assert r.status == "unavailable" and r.risk_category is None and "not implemented" in r.message


def test_project_module_real_function_kwargs_and_dict_styles(fake_ml_package):
    fake_ml_package(lambda **kw: {"risk_category": "Moderate", "score": 0.4, "model_version": "v1"})
    r = ml_service.predict(GOOD)
    assert (r.status, r.risk_category, r.score, r.model_version) == ("ok", "Moderate", 0.4, "v1")
    fake_ml_package(lambda input_data: {"risk_category": "Low"})  # the older 'one dict argument' style
    assert ml_service.predict(GOOD).risk_category == "Low"


def test_project_module_bad_return_is_an_error(fake_ml_package):
    fake_ml_package(lambda **kw: "oops")
    assert ml_service.predict(GOOD).status == "error"


def test_project_module_import_failure_is_unavailable(monkeypatch):
    monkeypatch.setenv("ML_BACKEND", "project_module")
    monkeypatch.setenv("ML_SCHEMA_CONFIRMED", "1")
    monkeypatch.delitem(sys.modules, "ml.predict", raising=False)  # the real ml.predict may already be imported
    monkeypatch.setitem(sys.modules, "ml", None)  # makes `import ml.predict` fail
    assert not ml_adapter.get_status().available


# --------------------------------------------------------------------------- the agent tool
def _use_draft_features_with_toy_model(tmp_path, monkeypatch):
    """Toy 3-column model behind the REAL feature schema (the ml_package backend is bypassed via ML_MODEL_PATH)."""
    import pandas as pd
    from sklearn.linear_model import LogisticRegression

    X = pd.DataFrame([[30, 22, 0], [35, 24, 0], [40, 25, 0], [45, 27, 1], [60, 33, 1], [65, 35, 1], [70, 36, 1], [58, 31, 1]],
                     columns=["age", "bmi", "bp"])
    model = LogisticRegression(max_iter=500).fit(X, [0, 0, 0, 0, 1, 1, 1, 1])
    joblib.dump(model, tmp_path / "draft.joblib")
    monkeypatch.setenv("ML_MODEL_PATH", str(tmp_path / "draft.joblib"))
    monkeypatch.setattr(
        ml_config, "to_model_row",
        lambda i: {"age": i["age"], "bmi": i["bmi"], "bp": int(i["hypertension"])},
    )


FULL = dict(age=62, gender="Female", hypertension=True, heart_disease=False, smoking_history="never", bmi=33.1,
            HbA1c_level=6.5, blood_glucose_level=150)


def test_agent_tool_missing_then_ok(tmp_path, monkeypatch):
    _use_draft_features_with_toy_model(tmp_path, monkeypatch)
    partial = run_tool_safely("predict_diabetes_risk", {"age": 62})
    assert partial["ok"] and partial["data"]["status"] == "missing_inputs"
    assert "bmi" in [m["name"] for m in partial["data"]["missing_inputs"]]
    full = run_tool_safely("predict_diabetes_risk", FULL)
    assert full["ok"] and full["data"]["status"] == "ok" and full["data"]["risk_category"] in ("0", "1")
    assert full["data"]["note"].startswith("Educational") and full["sources"] == []
    json.dumps(full)


def test_agent_tool_rejects_out_of_range_values_as_invalid_input(tmp_path, monkeypatch):
    _use_draft_features_with_toy_model(tmp_path, monkeypatch)
    env = run_tool_safely("predict_diabetes_risk", {**FULL, "bmi": 5})
    assert not env["ok"] and env["error"]["code"] == "invalid_input"


def test_end_to_end_ask_for_missing_values_then_predict(use_llm, tmp_path, monkeypatch, thread_id):
    from agent.graph import get_graph, run_agent

    _use_draft_features_with_toy_model(tmp_path, monkeypatch)
    captured = {}

    def second(messages):
        captured["system"] = messages[0].content
        return call("predict_diabetes_risk", {k: v for k, v in FULL.items() if k != "age"})  # age was collected earlier

    decision, final = use_llm(
        [call("predict_diabetes_risk", {"age": 62}),  # incomplete: the system asks the user itself (no tool call)
         second, finish()],
        final_text=final_json("Educational model estimate: category 1 [M1]. This is not a diagnosis."),
    )
    first = run_agent("Estimate my diabetes risk. I'm 62.", thread_id, False)
    assert first["status"] == "waiting_for_user"
    out = run_agent("female, BMI 33.1, hypertension yes, no heart disease, never smoked, HbA1c 6.5, glucose 150", thread_id, True)
    assert out["status"] == "finished" and "[1] ML risk model" in out["message"]
    assert "AVAILABLE; inputs: age" in captured["system"]  # the prompt told the model the tool is ready
    payload = json.loads(final.calls[0][1].content)
    assert payload["evidence"][0]["id"] == "M1" and payload["ml_tool_status"]["available"] is True


def test_prompt_tells_the_model_when_ml_is_unavailable(use_llm, thread_id):
    from agent.graph import run_agent

    decision, _ = use_llm([call("predict_diabetes_risk", {}), finish("unavailable")],
                          final_text=final_json("Personal risk prediction is not currently available."))
    out = run_agent("Can you estimate my diabetes risk?", thread_id, False)
    assert "NOT AVAILABLE" in decision.calls[0][0].content and "no trained model file" in decision.calls[0][0].content
    assert "not currently available" in out["message"]


def test_langchain_tool_wrapper_is_callable(toy_model):
    tool = ml_tool.build_langchain_tool()
    assert tool.name == "predict_diabetes_risk"
    result = tool.invoke({})  # no values given: a structured "missing_inputs" result, never a crash or a guess
    assert result["status"] == "missing_inputs" and "risk_category" not in result
