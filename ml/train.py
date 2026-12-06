"""Train and evaluate an XGBoost model for the new diabetes dataset."""
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from .preprocessing import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_preprocessor,
    validate_feature_columns,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "diabetes_prediction_dataset.csv"
MODEL_DIR = ROOT / "models"
EVALUATION_DIR = ROOT / "evaluation"
RANDOM_STATE = 42
MIN_VALIDATION_RECALL = 0.78

# Try several class weights without oversampling. The validation set chooses
# both the weight and threshold; the test set is held out until final evaluation.
SCALE_POS_WEIGHTS = [1.0, 2.0, 3.0, 5.0, 7.0, 9.0]


def choose_threshold(y_true, probabilities, minimum_recall):
    """Choose the highest-precision threshold that satisfies minimum recall."""
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    valid_indices = np.where(recall[:-1] >= minimum_recall)[0]

    if len(valid_indices) == 0:
        # Fallback: maximize recall if the requested constraint is impossible.
        best_index = int(np.argmax(recall[:-1]))
    else:
        best_index = int(valid_indices[np.argmax(precision[valid_indices])])

    threshold = float(thresholds[best_index])
    return threshold, float(precision[best_index]), float(recall[best_index])


def calculate_metrics(y_true, probabilities, threshold):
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
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    MODEL_DIR.mkdir(exist_ok=True)
    EVALUATION_DIR.mkdir(exist_ok=True)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}. Keep the CSV inside the ml folder."
        )

    data = pd.read_csv(DATA_PATH)
    validate_feature_columns(data)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' was not found.")

    data = data.dropna(subset=[TARGET_COLUMN]).copy()
    X = data[FEATURE_COLUMNS]
    y = data[TARGET_COLUMN].astype(int)

    if set(y.unique()) != {0, 1}:
        raise ValueError("Target 'diabetes' must contain both classes 0 and 1.")

    # First isolate the test set. It is not used for model/threshold selection.
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )

    # Split the remaining data into train and validation sets.
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.20,
        stratify=y_train_val, random_state=RANDOM_STATE
    )

    candidate_rows = []
    best = None

    for scale_weight in SCALE_POS_WEIGHTS:
        model = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    XGBClassifier(
                        n_estimators=500,
                        max_depth=5,
                        learning_rate=0.05,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_weight=3,
                        reg_lambda=1.0,
                        scale_pos_weight=scale_weight,
                        objective="binary:logistic",
                        eval_metric="logloss",
                        tree_method="hist",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        )

        model.fit(X_train, y_train)
        val_probabilities = model.predict_proba(X_val)[:, 1]
        threshold, _, _ = choose_threshold(
            y_val, val_probabilities, MIN_VALIDATION_RECALL
        )
        val_metrics = calculate_metrics(y_val, val_probabilities, threshold)

        row = {
            "scale_pos_weight": scale_weight,
            **{f"validation_{key}": value for key, value in val_metrics.items()},
            "validation_recall_target_met": (
                val_metrics["recall"] >= MIN_VALIDATION_RECALL
            ),
        }
        candidate_rows.append(row)

        # Select by validation precision subject to the recall constraint.
        # F1 and PR-AUC are retained for interpretation, not hidden.
        meets_recall = val_metrics["recall"] >= MIN_VALIDATION_RECALL
        score = (
            1 if meets_recall else 0,
            val_metrics["precision"],
            val_metrics["f1_score"],
        )
        if best is None or score > best["score"]:
            best = {
                "model": model,
                "threshold": threshold,
                "scale_pos_weight": scale_weight,
                "validation_metrics": val_metrics,
                "score": score,
            }

        print(
            f"scale_pos_weight={scale_weight:g} | "
            f"Val Precision={val_metrics['precision']:.4f} | "
            f"Recall={val_metrics['recall']:.4f} | "
            f"F1={val_metrics['f1_score']:.4f} | "
            f"Threshold={threshold:.4f}"
        )

    # Final evaluation exactly once on the untouched test set.
    test_probabilities = best["model"].predict_proba(X_test)[:, 1]
    test_metrics = calculate_metrics(
        y_test, test_probabilities, best["threshold"]
    )

    joblib.dump(best["model"], MODEL_DIR / "diabetes_xgboost.joblib")

    metadata = {
        "model_name": "XGBoost",
        "target_column": TARGET_COLUMN,
        "feature_columns": FEATURE_COLUMNS,
        "threshold": best["threshold"],
        "minimum_validation_recall": MIN_VALIDATION_RECALL,
        "selected_scale_pos_weight": best["scale_pos_weight"],
        "validation_metrics": best["validation_metrics"],
        "test_metrics": test_metrics,
        "random_state": RANDOM_STATE,
        "note": (
            "Threshold selected using validation data only. Test set was used "
            "only for final evaluation."
        ),
    }
    with open(MODEL_DIR / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    pd.DataFrame(candidate_rows).to_csv(
        EVALUATION_DIR / "training_comparison.csv", index=False
    )
    with open(EVALUATION_DIR / "final_test_metrics.json", "w", encoding="utf-8") as file:
        json.dump(test_metrics, file, indent=4)

    print("\nSelected model:")
    print(f"scale_pos_weight: {best['scale_pos_weight']}")
    print(f"threshold: {best['threshold']:.6f}")
    print("\nFinal Test Metrics:")
    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    print(f"\nSaved model to: {MODEL_DIR / 'diabetes_xgboost.joblib'}")
    print(f"Saved comparison to: {EVALUATION_DIR / 'training_comparison.csv'}")


if __name__ == "__main__":
    main()
