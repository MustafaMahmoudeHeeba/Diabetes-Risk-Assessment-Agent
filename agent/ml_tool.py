
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from . import ml_adapter, ml_config, ml_inputs
from .ml_schema import STATUS_ERROR, STATUS_INVALID_INPUT, build_input_model

TOOL_NAME = "predict_diabetes_risk"

# weight_kg / height_cm are optional helpers: BMI is computed from them (ml_inputs.to_model_inputs)
PredictDiabetesRiskInput = build_input_model(tuple(ml_config.FEATURES) + ml_inputs.HELPER_FEATURES, "PredictDiabetesRiskInput")

TOOL_DESCRIPTION = (
    "Run the trained machine-learning model to get an educational diabetes RISK ESTIMATE for the user "
    "(a category, not a diagnosis). Use it ONLY when the user asks for a personal risk estimate. Pass only the "
    "values the user actually gave and leave the others out - never guess or assume a value. Give weight_kg and height_cm "
    "(or bmi) as given; BMI is computed for you, and values from earlier messages are remembered. The result "
    "status tells you what happened: 'ok' (prediction), 'unavailable' (the model is not ready: say that "
    "personal risk prediction is not currently available; do not ask for measurements), 'missing_inputs' "
    "(ask the user for the listed values) or 'invalid_input'. Do not use it for general medical questions."
)


class MLToolError(Exception):
    """Invalid input or unexpected model failure. ``code`` is an envelope error code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def predict_diabetes_risk(**inputs: Any) -> Tuple[Dict[str, Any], List[dict]]:
    """Run one prediction attempt through the adapter. ML results have no document sources."""
    result = ml_adapter.predict_result(**ml_inputs.to_model_inputs(inputs))
    if result.status == STATUS_INVALID_INPUT:
        raise MLToolError("invalid_input", result.message)
    if result.status == STATUS_ERROR:
        raise MLToolError("tool_failed", result.message)
    return result.to_dict(), []


def status_for_prompt() -> Dict[str, Any]:
    """Small status dict for the prompts: {"available", "reason", "inputs": [feature names]}."""
    status = ml_adapter.get_status()
    return {
        "available": status.available,
        "reason": status.reason,
        "inputs": [f.name for f in ml_config.FEATURES] if status.available else [],
    }


def build_langchain_tool():
    """The same tool as a standalone LangChain ``StructuredTool`` (for use outside this agent's tool node)."""
    from langchain_core.tools import StructuredTool

    def _run(**kwargs: Any) -> Dict[str, Any]:
        try:
            data, _ = predict_diabetes_risk(**kwargs)
            return data
        except MLToolError as exc:
            return {"status": STATUS_ERROR, "message": exc.message}

    return StructuredTool.from_function(
        func=_run, name=TOOL_NAME, description=TOOL_DESCRIPTION, args_schema=PredictDiabetesRiskInput
    )
