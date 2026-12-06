
from __future__ import annotations

from typing import Any, Dict

from . import ml_service
from .ml_schema import STATUS_OK, STATUS_UNAVAILABLE, PredictionResult


class MLUnavailableError(RuntimeError):
    """The ML model cannot be used right now."""


def to_ml_payload(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Hook for renaming/transforming agent inputs. Default: drop values that were not given.

    (Mapping to the model's real COLUMNS belongs in ``ml_config.to_model_row``.)
    """
    return {k: v for k, v in inputs.items() if v is not None}


def get_status() -> ml_service.MLStatus:
    """Availability of the ML tool (never raises)."""
    return ml_service.get_status()


def predict_result(**inputs: Any) -> PredictionResult:
    """Structured prediction attempt (never raises; check ``result.status``)."""
    return ml_service.predict(to_ml_payload(inputs))


def predict(**inputs: Any) -> Dict[str, Any]:
    """Legacy-style call: returns the result dict, raises ``MLUnavailableError`` if the model is not usable."""
    result = predict_result(**inputs)
    if result.status == STATUS_UNAVAILABLE:
        raise MLUnavailableError(result.message)
    if result.status != STATUS_OK:
        raise RuntimeError(result.message)
    return result.to_dict()
