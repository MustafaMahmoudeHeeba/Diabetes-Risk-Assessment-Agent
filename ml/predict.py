"""Run predictions with either the full-feature or no-lab experiment model.

Besides the CLI (``python -m ml.predict``), this module exposes reusable functions for other Python code
(for example the agent): :func:`load_experiment`, :func:`predict_dataframe` and :func:`predict_diabetes_risk`.
"""
from pathlib import Path
import argparse
import json

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"

DEFAULT_EXPERIMENT = "full_features"
EXPERIMENTS = ("full_features", "without_lab_features")
LABELS = {0: "No diabetes", 1: "Diabetes detected"}

_LOADED = {}  # experiment -> (model, metadata, model mtime, metadata mtime)


def experiment_paths(experiment=DEFAULT_EXPERIMENT):
    """Return (model_path, metadata_path) of an experiment, independent of the working directory."""
    if experiment not in EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment '{experiment}'. Choose one of: {', '.join(EXPERIMENTS)}"
        )
    return MODEL_DIR / f"{experiment}.joblib", MODEL_DIR / f"{experiment}_metadata.json"


def load_experiment(experiment=DEFAULT_EXPERIMENT):
    """Load (and cache) the trained model and its metadata. Returns ``(model, metadata)``."""
    model_path, metadata_path = experiment_paths(experiment)
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Model '{experiment}' not found. Run `python -m ml.compare_features` first."
        )
    stamp = (model_path.stat().st_mtime, metadata_path.stat().st_mtime)
    cached = _LOADED.get(experiment)
    if cached and cached[2:] == stamp:
        return cached[0], cached[1]
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    model = joblib.load(model_path)
    _LOADED[experiment] = (model, metadata, *stamp)
    return model, metadata


def predict_dataframe(data, experiment=DEFAULT_EXPERIMENT):
    """Predict for a DataFrame. Returns ``(results_dataframe, metadata)``.

    Uses the feature columns and the threshold stored in the experiment's metadata.
    """
    model, metadata = load_experiment(experiment)
    feature_columns = metadata["feature_columns"]
    missing = [column for column in feature_columns if column not in data.columns]
    if missing:
        raise ValueError("Missing required feature columns: " + ", ".join(missing))

    probabilities = model.predict_proba(data[feature_columns])[:, 1]
    threshold = float(metadata["threshold"])
    predictions = (probabilities >= threshold).astype(int)

    results = data.copy()
    results["diabetes_probability"] = probabilities
    results["diabetes_prediction"] = predictions
    results["prediction_label"] = results["diabetes_prediction"].map(LABELS)
    return results, metadata


def predict_diabetes_risk(inputs, experiment=DEFAULT_EXPERIMENT):
    """Predict for ONE person given as a dict of feature values.

    Returns a structured dict::

        {"prediction": 0 or 1, "prediction_label": str, "probability": float,
         "threshold": float, "experiment": str, "feature_columns": [...]}

    Raises ``ValueError`` if a required feature is missing.
    """
    if not isinstance(inputs, dict):
        raise TypeError("inputs must be a dict of feature name -> value")
    results, metadata = predict_dataframe(pd.DataFrame([inputs]), experiment)
    row = results.iloc[0]
    return {
        "prediction": int(row["diabetes_prediction"]),
        "prediction_label": str(row["prediction_label"]),
        "probability": float(row["diabetes_probability"]),
        "threshold": float(metadata["threshold"]),
        "experiment": metadata.get("experiment", experiment),
        "feature_columns": list(metadata["feature_columns"]),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Predict diabetes using a selected trained XGBoost experiment."
    )
    parser.add_argument("--input", required=True, help="Input CSV containing the model's feature columns.")
    parser.add_argument(
        "--experiment", choices=["full_features", "without_lab_features"],
        default="full_features", help="Which comparison model to use (default: full_features).",
    )
    parser.add_argument(
        "--output", default="prediction_results.csv",
        help="Output CSV path (default: prediction_results.csv).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    data = pd.read_csv(input_path)
    results, metadata = predict_dataframe(data, args.experiment)
    threshold = float(metadata["threshold"])
    predictions = results["diabetes_prediction"]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Experiment: {args.experiment}")
    print(f"Predictions saved to: {output_path.resolve()}")
    print(f"Threshold used: {threshold:.6f}")
    print(f"Predicted positive cases: {int(predictions.sum())} / {len(predictions)}")


if __name__ == "__main__":
    main()
