
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .ml_schema import FeatureSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Experiment of the project's ML package (ml/predict.py) used by default: ml/models/full_features.joblib.
# Override with ML_EXPERIMENT=without_lab_features. (Kept as a literal so importing this file never imports ML code.)
DEFAULT_EXPERIMENT = "full_features"

# --------------------------------------------------------------------------- 1. input features
# These are the exact inputs of the trained `full_features` model (see ml/models/full_features_metadata.json,
# key "feature_columns"). Names, types and category spellings match the training data (diabetes_prediction_dataset.csv):
# category values are case-sensitive because the model's one-hot encoder silently ignores unknown spellings.
SCHEMA_IS_DRAFT = False
FEATURES: Tuple[FeatureSpec, ...] = (
    FeatureSpec("age", "float", "Age", min=0, max=120, unit="years"),
    FeatureSpec("gender", "category", "Gender as in the training data", choices=("Female", "Male", "Other")),
    FeatureSpec("hypertension", "bool", "Has hypertension (high blood pressure)"),
    FeatureSpec("heart_disease", "bool", "Has heart disease"),
    FeatureSpec(
        "smoking_history", "category", "Smoking history ('No Info' if unknown)",
        choices=("never", "former", "current", "not current", "ever", "No Info"),
    ),
    FeatureSpec("bmi", "float", "Body mass index", min=10, max=100, unit="kg/m2"),
    FeatureSpec("HbA1c_level", "float", "HbA1c (glycated haemoglobin) level", min=3, max=15, unit="%"),
    FeatureSpec("blood_glucose_level", "float", "Blood glucose level", min=40, max=600, unit="mg/dL"),
)


# --------------------------------------------------------------------------- 2. inputs -> model columns
def to_model_row(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Map the validated user inputs to the model's columns (names are identical; booleans become 0/1)."""
    row = dict(inputs)
    for name in ("hypertension", "heart_disease"):
        if name in row:
            row[name] = int(bool(row[name]))
    return row


# --------------------------------------------------------------------------- 3. output interpretation
# Class label -> text shown to the user. Empty = show the model's own label.
LABEL_MAP: Dict[str, str] = {
    "No diabetes": "Lower diabetes risk (the model does not flag diabetes)",
    "Diabetes detected": "Higher diabetes risk (the model flags diabetes)",
}
# Label of the "higher risk" class whose probability is reported as ``score`` (None = no score reported).
POSITIVE_CLASS: Optional[str] = None
# Optional probability bands, e.g. ((0.33, "Low"), (0.66, "Moderate"), (1.01, "High")). Only used if
# POSITIVE_CLASS is set and the model gives probabilities. None = use the model's predicted class label.
RISK_THRESHOLDS: Optional[Tuple[Tuple[float, str], ...]] = None


@dataclass(frozen=True)
class MLSettings:
    enabled: str = "auto"
    backend: str = "auto"
    model_path: Path = PROJECT_ROOT / "ml" / "models" / "diabetes_model.joblib"  # only for the "joblib" backend
    preprocessor_path: Optional[Path] = None
    model_path_set: bool = False  # True when ML_MODEL_PATH was given explicitly
    experiment: str = DEFAULT_EXPERIMENT  # which trained experiment the "ml_package" backend uses
    schema_confirmed: bool = False
    model_version: Optional[str] = None
    label_map: Dict[str, str] = field(default_factory=dict)


def _env_path(name: str) -> Optional[Path]:
    raw = (os.getenv(name) or "").strip().strip('"').strip("'")
    if not raw:
        return None
    p = Path(raw)
    return p if p.is_absolute() else PROJECT_ROOT / p


def get_settings() -> MLSettings:
    """Read the settings from the environment (call time, so tests and .env changes take effect)."""
    label_map = dict(LABEL_MAP)
    raw_map = (os.getenv("ML_LABEL_MAP") or "").strip()
    if raw_map:
        try:
            parsed = json.loads(raw_map)
            if isinstance(parsed, dict):
                label_map.update({str(k): str(v) for k, v in parsed.items()})
        except ValueError:
            pass
    default_model = MLSettings.model_path
    return MLSettings(
        enabled=(os.getenv("ML_TOOL_ENABLED") or "auto").strip().lower(),
        backend=(os.getenv("ML_BACKEND") or "auto").strip().lower(),
        model_path=_env_path("ML_MODEL_PATH") or default_model,
        preprocessor_path=_env_path("ML_PREPROCESSOR_PATH"),
        model_path_set=_env_path("ML_MODEL_PATH") is not None,
        experiment=(os.getenv("ML_EXPERIMENT") or DEFAULT_EXPERIMENT).strip(),
        # a verified (non-draft) schema needs no extra confirmation; ML_SCHEMA_CONFIRMED=1 still confirms a draft one
        schema_confirmed=(not SCHEMA_IS_DRAFT) or (os.getenv("ML_SCHEMA_CONFIRMED") or "").strip() == "1",
        model_version=(os.getenv("ML_MODEL_VERSION") or "").strip() or None,
        label_map=label_map,
    )
