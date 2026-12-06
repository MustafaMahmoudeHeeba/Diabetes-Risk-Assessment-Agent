
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Type

from pydantic import BaseModel, Field, ValidationError, create_model

# Result statuses (data.status of the tool result). Only "ok" contains a prediction.
STATUS_OK = "ok"
STATUS_UNAVAILABLE = "unavailable"  # model not installed / not enabled / schema not confirmed
STATUS_MISSING_INPUTS = "missing_inputs"  # model ready, but required values were not given
STATUS_INVALID_INPUT = "invalid_input"  # a given value is outside the allowed range / choices
STATUS_ERROR = "error"  # the model failed while predicting


@dataclass(frozen=True)
class FeatureSpec:
    """One user-facing input of the model."""

    name: str
    kind: str  # "int" | "float" | "bool" | "category"
    description: str
    required: bool = True
    min: Optional[float] = None
    max: Optional[float] = None
    choices: Tuple[str, ...] = ()  # for kind == "category"
    unit: Optional[str] = None


_PY_TYPES = {"int": int, "float": float, "bool": bool}


def _field_type(spec: FeatureSpec) -> Any:
    if spec.kind == "category":
        if not spec.choices:
            raise ValueError(f"Feature '{spec.name}' is a category but has no choices.")
        return Literal[tuple(spec.choices)]  # type: ignore[valid-type]
    if spec.kind not in _PY_TYPES:
        raise ValueError(f"Feature '{spec.name}' has unknown kind '{spec.kind}'.")
    return _PY_TYPES[spec.kind]


def build_input_model(features: Sequence[FeatureSpec], name: str = "PredictDiabetesRiskInput") -> Type[BaseModel]:
    """Create the pydantic input model from the feature list.

    Every field is optional at the schema level, so a missing value becomes a structured
    ``missing_inputs`` result (the LLM can then ask the user) instead of a validation crash.
    Ranges and choices are still enforced for the values that ARE given.
    """
    fields: Dict[str, Any] = {}
    for spec in features:
        constraints: Dict[str, Any] = {}
        if spec.kind in ("int", "float"):
            if spec.min is not None:
                constraints["ge"] = spec.min
            if spec.max is not None:
                constraints["le"] = spec.max
        text = spec.description + (f" ({spec.unit})" if spec.unit else "")
        fields[spec.name] = (Optional[_field_type(spec)], Field(None, description=text, **constraints))
    return create_model(name, **fields)  # type: ignore[call-overload]


@dataclass
class InputCheck:
    clean: Dict[str, Any] = field(default_factory=dict)
    missing: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)


def validate_inputs(raw: Dict[str, Any], features: Sequence[FeatureSpec], model: Optional[Type[BaseModel]] = None) -> InputCheck:
    """Validate raw input values against the feature list. Never raises."""
    check = InputCheck()
    given = {k: v for k, v in (raw or {}).items() if v is not None and v != ""}
    known = {f.name for f in features}
    unexpected = sorted(set(given) - known)
    if unexpected:
        check.errors.append("Unexpected field(s): " + ", ".join(unexpected))
        given = {k: v for k, v in given.items() if k in known}
    try:
        validated = (model or build_input_model(features))(**given)
        check.clean = {k: v for k, v in validated.model_dump().items() if v is not None}
    except ValidationError as exc:
        for err in exc.errors():
            loc = ".".join(str(p) for p in err.get("loc", ())) or "input"
            check.errors.append(f"{loc}: {err.get('msg', 'invalid')}")
        return check
    check.missing = [f.name for f in features if f.required and f.name not in check.clean]
    return check


def describe_missing(features: Sequence[FeatureSpec], names: Sequence[str]) -> List[Dict[str, Any]]:
    """Human-readable description of missing features (used by the agent to ask the user)."""
    by_name = {f.name: f for f in features}
    out = []
    for n in names:
        f = by_name.get(n)
        if f is None:
            continue
        item: Dict[str, Any] = {"name": f.name, "description": f.description}
        if f.unit:
            item["unit"] = f.unit
        if f.choices:
            item["choices"] = list(f.choices)
        if f.min is not None or f.max is not None:
            item["allowed_range"] = [f.min, f.max]
        out.append(item)
    return out


@dataclass
class PredictionResult:
    """Structured outcome of one prediction attempt. Only ``status == "ok"`` carries a prediction."""

    status: str
    message: str
    available: bool = False
    risk_category: Optional[str] = None
    score: Optional[float] = None  # probability of the configured positive class, if known
    class_probabilities: Optional[Dict[str, float]] = None
    inputs_used: Optional[Dict[str, Any]] = None
    missing_inputs: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    model_version: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)  # backend extras: prediction, probability, threshold, experiment

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {"status": self.status, "message": self.message, "available": self.available}
        if self.status == STATUS_OK:
            data.update(
                {
                    "risk_category": self.risk_category,
                    "score": self.score,
                    "class_probabilities": self.class_probabilities,
                    "inputs_used": self.inputs_used,
                    "model_version": self.model_version,
                    **self.details,
                    "note": "Educational model estimate, not a diagnosis.",
                }
            )
        if self.missing_inputs:
            data["missing_inputs"] = self.missing_inputs
        if self.errors:
            data["errors"] = self.errors
        return data
