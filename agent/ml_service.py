
from __future__ import annotations

import dataclasses
import importlib
import inspect
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from . import ml_config
from .ml_schema import (
    STATUS_ERROR,
    STATUS_INVALID_INPUT,
    STATUS_MISSING_INPUTS,
    STATUS_OK,
    STATUS_UNAVAILABLE,
    PredictionResult,
    build_input_model,
    describe_missing,
    validate_inputs,
)


class BackendUnavailable(RuntimeError):
    """The model cannot be used right now (not installed, cannot be loaded, stub not implemented...)."""


@dataclass
class RawPrediction:
    label: Any
    probabilities: Optional[Dict[str, float]] = None
    score: Optional[float] = None
    version: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MLStatus:
    available: bool
    reason: str
    backend: Optional[str] = None
    model_version: Optional[str] = None
    schema_confirmed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "reason": self.reason,
            "backend": self.backend,
            "model_version": self.model_version,
            "schema_confirmed": self.schema_confirmed,
        }


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ml_config.PROJECT_ROOT))
    except Exception:
        return str(path)


# --------------------------------------------------------------------------- joblib backend
_CACHE: Dict[Tuple[str, float], Any] = {}
_CACHE_LOCK = threading.Lock()


def _load_joblib(path: Path) -> Any:
    """Load (and cache by path + modification time) a joblib file. Only load files you trust."""
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError as exc:
        raise BackendUnavailable(f"file not found: {_display_path(path)}") from exc
    with _CACHE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
    try:
        import joblib  # lazy: not needed unless a model file is used

        obj = joblib.load(path)
    except Exception as exc:
        raise BackendUnavailable(f"could not load {_display_path(path)} ({type(exc).__name__})") from exc
    with _CACHE_LOCK:
        _CACHE[key] = obj
    return obj


class JoblibBackend:
    name = "joblib"

    def __init__(self, settings: ml_config.MLSettings):
        self.settings = settings

    def check(self) -> Optional[str]:
        """None when ready, otherwise the reason why not."""
        if not self.settings.model_path.exists():
            return f"no trained model file found at '{_display_path(self.settings.model_path)}'"
        pre = self.settings.preprocessor_path
        if pre is not None and not pre.exists():
            return f"preprocessor file not found at '{_display_path(pre)}'"
        return None

    def predict(self, row: Dict[str, Any]) -> RawPrediction:
        model = _load_joblib(self.settings.model_path)
        pre = _load_joblib(self.settings.preprocessor_path) if self.settings.preprocessor_path else None
        try:
            import pandas as pd

            frame: Any = pd.DataFrame([row])
        except Exception:  # pandas missing: fall back to a plain row (works for numpy-style models)
            frame = [list(row.values())]
        if pre is not None:
            frame = pre.transform(frame)
        if hasattr(model, "predict_proba"):
            proba = list(model.predict_proba(frame)[0])
            classes = list(getattr(model, "classes_", range(len(proba))))
            best = max(range(len(proba)), key=lambda i: proba[i])
            probs = {str(c): round(float(p), 4) for c, p in zip(classes, proba)}
            return RawPrediction(label=classes[best], probabilities=probs)
        return RawPrediction(label=model.predict(frame)[0])


# --------------------------------------------------------------------------- legacy project-module backend
class ProjectModuleBackend:
    """Adapter for the project's own ``ml.predict.predict_diabetes_risk`` (kwargs or a single dict)."""

    name = "project_module"

    def __init__(self, settings: ml_config.MLSettings):
        self.settings = settings

    def _function(self):
        try:
            module = importlib.import_module("ml.predict")
            return getattr(module, "predict_diabetes_risk")
        except Exception as exc:
            raise BackendUnavailable(f"ml.predict could not be imported ({type(exc).__name__})") from exc

    def check(self) -> Optional[str]:
        try:
            self._function()
        except BackendUnavailable as exc:
            return str(exc)
        return None

    def predict(self, row: Dict[str, Any]) -> RawPrediction:
        func = self._function()
        try:
            params = list(inspect.signature(func).parameters.values())
        except (TypeError, ValueError):
            params = []
        takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params) or all(
            name in {p.name for p in params} for name in row
        )
        try:
            result = func(**row) if takes_kwargs or not params else func(row)
        except NotImplementedError as exc:
            raise BackendUnavailable("ml.predict is not implemented yet") from exc
        except FileNotFoundError as exc:
            raise BackendUnavailable("the saved model file used by ml.predict was not found") from exc
        if not isinstance(result, dict) or "risk_category" not in result:
            raise RuntimeError("ml.predict did not return a dict with 'risk_category'")
        score = result.get("score")
        return RawPrediction(
            label=result["risk_category"],
            score=float(score) if isinstance(score, (int, float)) else None,
            version=result.get("model_version"),
        )


# --------------------------------------------------------------------------- project ML package backend (default)
class MLPackageBackend:
    """Calls the project's own ``ml.predict`` module (``load_experiment`` / ``predict_diabetes_risk``).

    Model loading, preprocessing, probability and the metadata threshold all stay inside ``ml/``; this class
    only passes the row in and copies the structured result out. Default experiment: ``full_features``.
    """

    name = "ml_package"

    def __init__(self, settings: ml_config.MLSettings):
        self.settings = settings

    def _module(self):
        root = str(ml_config.PROJECT_ROOT)
        if root not in sys.path:  # make `import ml` independent of the working directory
            sys.path.insert(0, root)
        try:
            return importlib.import_module("ml.predict")
        except Exception as exc:
            raise BackendUnavailable(f"ml.predict could not be imported ({type(exc).__name__}: {str(exc)[:120]})") from exc

    def _metadata(self) -> Dict[str, Any]:
        module = self._module()
        try:
            return module.load_experiment(self.settings.experiment)[1]
        except FileNotFoundError as exc:
            raise BackendUnavailable(
                f"no trained model files for experiment '{self.settings.experiment}' in ml/models"
            ) from exc
        except ValueError as exc:  # unknown experiment name
            raise BackendUnavailable(str(exc)) from exc
        except Exception as exc:
            raise BackendUnavailable(f"could not load ML experiment '{self.settings.experiment}' ({type(exc).__name__})") from exc

    def check(self) -> Optional[str]:
        try:
            self._metadata()
        except BackendUnavailable as exc:
            return str(exc)
        return None

    def features(self, features):
        """Inputs the loaded experiment does not use (e.g. lab values for ``without_lab_features``) become optional."""
        used = set(self._metadata().get("feature_columns") or [])
        return tuple(f if f.name in used else dataclasses.replace(f, required=False) for f in features)

    def predict(self, row: Dict[str, Any]) -> RawPrediction:
        module = self._module()
        result = module.predict_diabetes_risk(row, experiment=self.settings.experiment)
        return RawPrediction(
            label=result["prediction_label"],
            score=float(result["probability"]),
            version=self.settings.model_version or str(result["experiment"]),
            details={
                "prediction": int(result["prediction"]),
                "probability": float(result["probability"]),
                "threshold": float(result["threshold"]),
                "experiment": str(result["experiment"]),
            },
        )


# --------------------------------------------------------------------------- status
def _select_backend(settings: ml_config.MLSettings):
    if settings.backend == "project_module":
        return ProjectModuleBackend(settings)
    if settings.backend == "ml_package":
        return MLPackageBackend(settings)
    if settings.backend == "joblib":
        return JoblibBackend(settings)
    if settings.backend == "auto":  # an explicit ML_MODEL_PATH selects a raw joblib model, otherwise the project's ML package
        return JoblibBackend(settings) if settings.model_path_set or settings.preprocessor_path else MLPackageBackend(settings)
    return None


def get_status(settings: Optional[ml_config.MLSettings] = None) -> MLStatus:
    """Is the ML tool usable right now, and if not, why? Never raises."""
    try:
        s = settings or ml_config.get_settings()
        if s.enabled == "0":
            return MLStatus(False, "the ML tool is switched off (ML_TOOL_ENABLED=0)", schema_confirmed=s.schema_confirmed)
        backend = _select_backend(s)
        if backend is None:
            return MLStatus(False, f"unknown ML_BACKEND '{s.backend}'", schema_confirmed=s.schema_confirmed)
        problem = backend.check()
        if problem:
            return MLStatus(False, problem, backend.name, s.model_version, s.schema_confirmed)
        if not s.schema_confirmed:
            return MLStatus(
                False,
                "the model's input schema has not been confirmed (check FEATURES in ml_config.py, then set "
                "ML_SCHEMA_CONFIRMED=1)",
                backend.name,
                s.model_version,
                False,
            )
        if isinstance(backend, JoblibBackend):
            _load_joblib(s.model_path)  # fail early (and cache) if the file is unreadable
            if s.preprocessor_path:
                _load_joblib(s.preprocessor_path)
        return MLStatus(True, "ready", backend.name, s.model_version, True)
    except BackendUnavailable as exc:
        return MLStatus(False, str(exc))
    except Exception as exc:  # status must never break the agent
        return MLStatus(False, f"ML status check failed ({type(exc).__name__})")


# --------------------------------------------------------------------------- prediction
def _input_model():
    """Built from ml_config.FEATURES on every call (cheap) so edits and tests are never stale."""
    return build_input_model(ml_config.FEATURES)


def _risk_label(raw: RawPrediction, settings: ml_config.MLSettings) -> Tuple[str, Optional[float]]:
    """Category text and score. Thresholds are used only if the project configured them."""
    score = raw.score
    if raw.probabilities is not None and ml_config.POSITIVE_CLASS is not None:
        score = raw.probabilities.get(str(ml_config.POSITIVE_CLASS))
    if ml_config.RISK_THRESHOLDS and score is not None:
        for upper, name in ml_config.RISK_THRESHOLDS:
            if score < upper:
                return name, score
        return ml_config.RISK_THRESHOLDS[-1][1], score
    label = str(raw.label)
    return settings.label_map.get(label, label), score


def active_features():
    """Features of the selected experiment: what the model uses is required, anything else is optional."""
    backend = _select_backend(ml_config.get_settings())
    return backend.features(ml_config.FEATURES) if hasattr(backend, "features") else ml_config.FEATURES


def predict(inputs: Dict[str, Any]) -> PredictionResult:
    """Validate the inputs and run the model. Never raises and never invents a result."""
    try:
        settings = ml_config.get_settings()
        status = get_status(settings)
        if not status.available:  # availability is checked BEFORE asking for any input values
            return PredictionResult(
                status=STATUS_UNAVAILABLE,
                message=f"Personal risk prediction is not currently available: {status.reason}.",
                available=False,
            )
        backend = _select_backend(settings)
        features = backend.features(ml_config.FEATURES) if hasattr(backend, "features") else ml_config.FEATURES
        check = validate_inputs(inputs, features, _input_model())
        if check.errors:
            return PredictionResult(
                status=STATUS_INVALID_INPUT,
                message="Some input values are not valid: " + "; ".join(check.errors),
                available=True,
                errors=check.errors,
            )
        if check.missing:
            return PredictionResult(
                status=STATUS_MISSING_INPUTS,
                message="The model is ready but these required values were not provided: " + ", ".join(check.missing),
                available=True,
                missing_inputs=describe_missing(features, check.missing),
            )
        row = ml_config.to_model_row(check.clean)
        raw = backend.predict(row)  # type: ignore[union-attr]
        category, score = _risk_label(raw, settings)
        return PredictionResult(
            status=STATUS_OK,
            message="Educational risk estimate from the ML model (not a diagnosis).",
            available=True,
            risk_category=category,
            score=score,
            class_probabilities=raw.probabilities,
            inputs_used=check.clean,
            model_version=raw.version or settings.model_version,
            details=raw.details,
        )
    except BackendUnavailable as exc:
        return PredictionResult(status=STATUS_UNAVAILABLE, message=f"Personal risk prediction is not currently available: {exc}.")
    except Exception as exc:  # model/library failure: report, never crash the agent
        return PredictionResult(
            status=STATUS_ERROR,
            message=f"The model could not produce a prediction ({type(exc).__name__}).",
            available=True,
            errors=[f"{type(exc).__name__}: {str(exc)[:200]}"],
        )
