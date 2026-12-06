
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .ml_schema import FeatureSpec

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --------------------------------------------------------------------------- 1. input features
# DRAFT. These ten inputs are the draft contract that was kept (commented out) in tools.py. They are NOT
# verified against a trained model. Replace this list with the real training schema, then confirm it with
# ML_SCHEMA_CONFIRMED=1. Do not add features the model was not trained on.
SCHEMA_IS_DRAFT = True
FEATURES: Tuple[FeatureSpec, ...] = (
    FeatureSpec("age_years", "int", "Age in years", min=18, max=120, unit="years"),
    FeatureSpec("sex", "category", "Sex (female or male)", choices=("female", "male")),
    FeatureSpec("height_cm", "float", "Height", min=100, max=230, unit="cm"),
    FeatureSpec("weight_kg", "float", "Weight", min=30, max=300, unit="kg"),
    FeatureSpec("high_blood_pressure", "bool", "Ever told by a professional of high blood pressure"),
    FeatureSpec("high_cholesterol", "bool", "Ever told by a professional of high cholesterol"),
    FeatureSpec("general_health", "int", "Self-rated health: 1 excellent ... 5 poor", min=1, max=5),
    FeatureSpec("physically_active", "bool", "Any physical activity in the past 30 days"),
    FeatureSpec("smoked_100_cigarettes", "bool", "Smoked at least 100 cigarettes in lifetime"),
    FeatureSpec("heart_disease_or_attack", "bool", "Ever had coronary heart disease or a heart attack"),
)


# --------------------------------------------------------------------------- 2. inputs -> model columns
def to_model_row(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Map the validated user inputs to the exact columns your model was trained on.

    Default: identity (model columns == FEATURES names). Edit this if your model expects different column
    names, derived values (e.g. BMI from height and weight) or encodings. Example:

        row = dict(inputs)
        row["bmi"] = inputs["weight_kg"] / (inputs["height_cm"] / 100) ** 2
        row.pop("height_cm"); row.pop("weight_kg")
        return row
    """
    return dict(inputs)


# --------------------------------------------------------------------------- 3. output interpretation
# Class label -> text shown to the user. Empty = show the model's own label.
LABEL_MAP: Dict[str, str] = {}
# Label of the "higher risk" class whose probability is reported as ``score`` (None = no score reported).
POSITIVE_CLASS: Optional[str] = None
# Optional probability bands, e.g. ((0.33, "Low"), (0.66, "Moderate"), (1.01, "High")). Only used if
# POSITIVE_CLASS is set and the model gives probabilities. None = use the model's predicted class label.
RISK_THRESHOLDS: Optional[Tuple[Tuple[float, str], ...]] = None


@dataclass(frozen=True)
class MLSettings:
    enabled: str = "auto"
    backend: str = "auto"
    model_path: Path = PROJECT_ROOT / "ml" / "models" / "diabetes_model.joblib"
    preprocessor_path: Optional[Path] = None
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
        schema_confirmed=(os.getenv("ML_SCHEMA_CONFIRMED") or "").strip() == "1",
        model_version=(os.getenv("ML_MODEL_VERSION") or "").strip() or None,
        label_map=label_map,
    )
