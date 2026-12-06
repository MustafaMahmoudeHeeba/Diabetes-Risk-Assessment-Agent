"""Run predictions with either the full-feature or no-lab experiment model."""
from pathlib import Path
import argparse
import json

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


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

    model_path = MODEL_DIR / f"{args.experiment}.joblib"
    metadata_path = MODEL_DIR / f"{args.experiment}_metadata.json"
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Model '{args.experiment}' not found. Run `python -m ml.compare_features` first."
        )

    data = pd.read_csv(input_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    feature_columns = metadata["feature_columns"]
    missing = [column for column in feature_columns if column not in data.columns]
    if missing:
        raise ValueError("Missing required feature columns: " + ", ".join(missing))

    model = joblib.load(model_path)
    probabilities = model.predict_proba(data[feature_columns])[:, 1]
    threshold = float(metadata["threshold"])
    predictions = (probabilities >= threshold).astype(int)

    results = data.copy()
    results["diabetes_probability"] = probabilities
    results["diabetes_prediction"] = predictions
    results["prediction_label"] = results["diabetes_prediction"].map(
        {0: "No diabetes", 1: "Diabetes detected"}
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, index=False)
    print(f"Experiment: {args.experiment}")
    print(f"Predictions saved to: {output_path.resolve()}")
    print(f"Threshold used: {threshold:.6f}")
    print(f"Predicted positive cases: {int(predictions.sum())} / {len(predictions)}")


if __name__ == "__main__":
    main()
