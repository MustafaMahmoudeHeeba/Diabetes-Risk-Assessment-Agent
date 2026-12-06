"""Collect, validate and complete the inputs of a personal-risk assessment BEFORE the ML tool is called.

The LLM only passes the values of the newest message to ``predict_diabetes_risk``. This module keeps what was
collected earlier in the request (``state["ml_inputs"]``), validates each new value, derives BMI from weight and height,
decides which required model features are still missing, and builds the follow-up question. The ML tool is called only when
nothing is missing. The feature list itself comes from ``ml_config.FEATURES`` (the model's schema) and the selected
experiment (``ml_service.active_features``): no second schema is defined here.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import ml_config
from .ml_schema import FeatureSpec, validate_inputs

# Helper inputs: not model features, only used to derive BMI = weight_kg / (height_m ** 2).
HELPER_FEATURES: Tuple[FeatureSpec, ...] = (
    FeatureSpec("weight_kg", "float", "Weight (use together with height_cm instead of bmi)", min=20, max=500, unit="kg"),
    FeatureSpec("height_cm", "float", "Height (use together with weight_kg instead of bmi)", min=50, max=260, unit="cm"),
)
HELPER_NAMES = tuple(f.name for f in HELPER_FEATURES)

_ARABIC = re.compile(r"[؀-ۿ]")

# Question wording (English / Arabic). Unknown features fall back to the FeatureSpec description.
_LABELS: Dict[str, Tuple[str, str]] = {
    "age": ("age (years)", "العمر (بالسنوات)"),
    "gender": ("gender (Female / Male / Other)", "النوع (ذكر / أنثى / آخر)"),
    "hypertension": ("do you have hypertension (high blood pressure)? yes/no", "هل لديك ارتفاع في ضغط الدم؟ نعم/لا"),
    "heart_disease": ("do you have heart disease? yes/no", "هل لديك مرض في القلب؟ نعم/لا"),
    "smoking_history": (
        "smoking history (never / former / current / not current / ever / No Info)",
        "تاريخ التدخين (لم يدخن أبداً / سابقاً / حالياً / لا أعرف)",
    ),
    "bmi_or_weight_height": ("your BMI, or your weight (kg) and height (cm)", "مؤشر كتلة الجسم، أو وزنك (كجم) وطولك (سم)"),
    "weight_kg": ("weight (kg)", "الوزن (كجم)"),
    "height_cm": ("height (cm)", "الطول (سم)"),
    "bmi": ("BMI", "مؤشر كتلة الجسم"),
    "HbA1c_level": ("HbA1c level (%)", "نسبة السكر التراكمي HbA1c (%)"),
    "blood_glucose_level": ("blood glucose level (mg/dL)", "مستوى سكر الدم (ملجم/دل)"),
}


@dataclass
class GateResult:
    stored: Dict[str, Any]  # everything collected so far (becomes state["ml_inputs"])
    model_args: Optional[Dict[str, Any]] = None  # model features for the tool call; None while something is missing
    missing: List[str] = field(default_factory=list)  # feature names still needed ("bmi_or_weight_height" for BMI)
    errors: List[str] = field(default_factory=list)  # invalid values that must be corrected

    @property
    def ready(self) -> bool:
        return self.model_args is not None


def _specs() -> Dict[str, FeatureSpec]:
    return {f.name: f for f in tuple(ml_config.FEATURES) + HELPER_FEATURES}


def _normalise(spec: FeatureSpec, value: Any) -> Any:
    """Trim text and match category words to the training spelling ignoring case ('male' -> 'Male')."""
    if isinstance(value, str):
        value = value.strip()
        if spec.kind == "category":
            for choice in spec.choices:
                if choice.lower() == value.lower():
                    return choice
    return value


def derive_bmi(weight_kg: float, height_cm: float) -> float:
    """BMI = weight_kg / (height_m ** 2), rounded to 2 decimals."""
    return round(float(weight_kg) / (float(height_cm) / 100.0) ** 2, 2)


def to_model_inputs(inputs: Dict[str, Any]) -> Dict[str, Any]:
    """Drop the helper fields; derive BMI from weight/height when no BMI was given."""
    row = {k: v for k, v in inputs.items() if k not in HELPER_NAMES}
    if row.get("bmi") is None and inputs.get("weight_kg") is not None and inputs.get("height_cm") is not None:
        row["bmi"] = derive_bmi(inputs["weight_kg"], inputs["height_cm"])
    return row


def gate(new_args: Dict[str, Any], stored: Optional[Dict[str, Any]], features: Sequence[FeatureSpec]) -> GateResult:
    """Merge the newly given values into the stored ones and decide whether the ML tool may run.

    Valid new values overwrite older ones; absent or invalid values never overwrite anything and nothing is invented.
    ``features`` are the model features of the selected experiment (``required`` marks what must be present).
    """
    specs = _specs()
    all_specs = tuple(specs.values())
    merged: Dict[str, Any] = {k: v for k, v in (stored or {}).items() if k in specs}
    clean: Dict[str, Any] = {}
    errors: List[str] = []
    for key, value in (new_args or {}).items():
        spec = specs.get(key)
        if spec is None or value is None or value == "":
            continue
        check = validate_inputs({key: _normalise(spec, value)}, all_specs)
        if check.errors:
            errors.extend(check.errors)
        else:
            clean.update(check.clean)
    merged.update(clean)

    # BMI: a directly given value is used as it is; otherwise it is computed once weight AND height are both known.
    if "bmi" not in clean and "weight_kg" in merged and "height_cm" in merged and ("weight_kg" in clean or "height_cm" in clean):
        bmi = derive_bmi(merged["weight_kg"], merged["height_cm"])
        low, high = specs["bmi"].min, specs["bmi"].max
        if (low is not None and bmi < low) or (high is not None and bmi > high):
            errors.append(f"weight_kg/height_cm: the BMI computed from them ({bmi}) is not plausible")
            merged.pop("weight_kg", None)
            merged.pop("height_cm", None)
        else:
            merged["bmi"] = bmi

    missing: List[str] = []
    for spec in features:
        if not spec.required or spec.name in merged:
            continue
        if spec.name == "bmi":
            if "weight_kg" in merged:
                missing.append("height_cm")
            elif "height_cm" in merged:
                missing.append("weight_kg")
            else:
                missing.append("bmi_or_weight_height")
        else:
            missing.append(spec.name)

    result = GateResult(stored=merged, missing=missing, errors=errors)
    if not missing and not errors:
        result.model_args = {k: v for k, v in to_model_inputs(merged).items() if k in specs}
    return result


def is_arabic(text: str) -> bool:
    return bool(_ARABIC.search(text or ""))


def build_question(result: GateResult, features: Sequence[FeatureSpec], arabic: bool = False) -> str:
    """Deterministic follow-up question: what is still missing (or invalid) and what is already collected."""
    by_name = {f.name: f for f in tuple(features) + HELPER_FEATURES}

    def label(name: str) -> str:
        pair = _LABELS.get(name)
        if pair:
            return pair[1] if arabic else pair[0]
        spec = by_name.get(name)
        return (spec.description if spec else name) + (f" ({spec.unit})" if spec and spec.unit else "")

    collected = ", ".join(f"{k}={v}" for k, v in result.stored.items())
    sep = "، " if arabic else ", "
    parts: List[str] = []
    if result.errors:
        parts.append(("بعض القيم غير صالحة، من فضلك صححها: " if arabic else "Some values look invalid, please correct them: ")
                     + "; ".join(result.errors) + ".")
    if result.missing:
        parts.append(("لتقدير الخطر أحتاج أيضاً إلى: " if arabic else "To estimate your risk I still need: ")
                     + sep.join(label(n) for n in result.missing) + ".")
    if collected:
        parts.append(("تم تسجيل: " if arabic else "Already noted: ") + collected + ".")
    parts.append("(القيم تُستخدم فقط لهذا التقدير التعليمي.)" if arabic else "(The values are used only for this educational estimate.)")
    return " ".join(parts)
