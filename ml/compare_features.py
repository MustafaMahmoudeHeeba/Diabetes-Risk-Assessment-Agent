"""Compare XGBoost with all features vs. without HbA1c/glucose.

Both experiments use identical stratified train/validation/test row splits.
The test set is used only once per experiment for final evaluation.
"""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, confusion_matrix, f1_score,
    precision_score, recall_score, roc_auc_score, precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .preprocessing import (
    FEATURE_COLUMNS, TARGET_COLUMN, build_preprocessor, validate_feature_columns,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "diabetes_prediction_dataset.csv"
MODEL_DIR = ROOT / "models"
EVALUATION_DIR = ROOT / "evaluation"
RANDOM_STATE = 42
MIN_VALIDATION_RECALL = 0.78
SCALE_POS_WEIGHTS = [1.0, 2.0, 3.0, 5.0, 7.0, 9.0]

EXPERIMENTS = {
    "full_features": FEATURE_COLUMNS,
    "without_lab_features": [
        "age", "hypertension", "heart_disease", "bmi", "gender", "smoking_history"
    ],
}


def choose_threshold(y_true, probabilities):
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    valid = np.where(recall[:-1] >= MIN_VALIDATION_RECALL)[0]
    index = int(valid[np.argmax(precision[valid])]) if len(valid) else int(np.argmax(recall[:-1]))
    return float(thresholds[index])


def metrics(y_true, probabilities, threshold):
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "pr_auc_average_precision": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "true_negative": int(tn), "false_positive": int(fp),
        "false_negative": int(fn), "true_positive": int(tp),
    }


def make_model(feature_columns, scale_weight):
    return Pipeline([
        ("preprocessor", build_preprocessor(feature_columns)),
        ("classifier", XGBClassifier(
            n_estimators=500, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
            reg_lambda=1.0, scale_pos_weight=scale_weight,
            objective="binary:logistic", eval_metric="logloss",
            tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1,
        )),
    ])


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    MODEL_DIR.mkdir(exist_ok=True)
    EVALUATION_DIR.mkdir(exist_ok=True)
    data = pd.read_csv(DATA_PATH)
    validate_feature_columns(data)
    data = data.dropna(subset=[TARGET_COLUMN]).copy()
    X, y = data[FEATURE_COLUMNS], data[TARGET_COLUMN].astype(int)
    if set(y.unique()) != {0, 1}:
        raise ValueError("Target 'diabetes' must contain both classes 0 and 1.")

    # Create the split once, then reuse the exact same row indices for both models.
    train_val_idx, test_idx = train_test_split(
        np.arange(len(data)), test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.20, stratify=y.iloc[train_val_idx],
        random_state=RANDOM_STATE,
    )

    all_results = []
    summary = {}
    for experiment_name, features in EXPERIMENTS.items():
        print(f"\n{'=' * 18} {experiment_name} {'=' * 18}", flush=True)
        X_train, X_val, X_test = X.iloc[train_idx][features], X.iloc[val_idx][features], X.iloc[test_idx][features]
        y_train, y_val, y_test = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]
        best = None

        for weight in SCALE_POS_WEIGHTS:
            model = make_model(features, weight)
            model.fit(X_train, y_train)
            val_probs = model.predict_proba(X_val)[:, 1]
            threshold = choose_threshold(y_val, val_probs)
            val_metrics = metrics(y_val, val_probs, threshold)
            row = {
                "experiment": experiment_name, "scale_pos_weight": weight,
                **{f"validation_{k}": v for k, v in val_metrics.items()},
            }
            all_results.append(row)
            score = (
                int(val_metrics["recall"] >= MIN_VALIDATION_RECALL),
                val_metrics["precision"], val_metrics["f1_score"],
            )
            if best is None or score > best["score"]:
                best = {"model": model, "threshold": threshold, "weight": weight,
                        "validation_metrics": val_metrics, "score": score}
            print(
                f"weight={weight:g} | val precision={val_metrics['precision']:.4f} "
                f"recall={val_metrics['recall']:.4f} f1={val_metrics['f1_score']:.4f} "
                f"threshold={threshold:.4f}", flush=True,
            )

        test_probs = best["model"].predict_proba(X_test)[:, 1]
        test_metrics = metrics(y_test, test_probs, best["threshold"])
        model_path = MODEL_DIR / f"{experiment_name}.joblib"
        metadata_path = MODEL_DIR / f"{experiment_name}_metadata.json"
        joblib.dump(best["model"], model_path)
        metadata = {
            "experiment": experiment_name,
            "feature_columns": features,
            "target_column": TARGET_COLUMN,
            "threshold": best["threshold"],
            "selected_scale_pos_weight": best["weight"],
            "minimum_validation_recall": MIN_VALIDATION_RECALL,
            "validation_metrics": best["validation_metrics"],
            "test_metrics": test_metrics,
            "random_state": RANDOM_STATE,
            "test_rows_identical_across_experiments": True,
        }
        metadata_path.write_text(json.dumps(metadata, indent=4), encoding="utf-8")
        summary[experiment_name] = test_metrics
        print(f"\n{experiment_name} TEST METRICS:", flush=True)
        for key, value in test_metrics.items():
            print(f"{key}: {value}", flush=True)
        print(f"Saved model: {model_path}", flush=True)

    pd.DataFrame(all_results).to_csv(EVALUATION_DIR / "feature_experiment_candidates.csv", index=False)
    (EVALUATION_DIR / "feature_experiment_test_metrics.json").write_text(
        json.dumps(summary, indent=4), encoding="utf-8"
    )
    comparison = pd.DataFrame(summary).T
    comparison.to_csv(EVALUATION_DIR / "feature_experiment_comparison.csv", index_label="experiment")
    print("\nCOMPARISON (test set):")
    print(comparison[["precision", "recall", "f1_score", "pr_auc_average_precision", "roc_auc"]].to_string())


if __name__ == "__main__":
    main()
