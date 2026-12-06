"""Preprocessing utilities for diabetes_prediction_dataset.csv."""
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET_COLUMN = "diabetes"

NUMERIC_FEATURES = [
    "age",
    "hypertension",
    "heart_disease",
    "bmi",
    "HbA1c_level",
    "blood_glucose_level",
]

CATEGORICAL_FEATURES = [
    "gender",
    "smoking_history",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def build_preprocessor(feature_columns=None):
    """Build a leakage-safe preprocessing transformer.

    Numeric columns are median-imputed. Categorical columns are most-frequent
    imputed and one-hot encoded. The transformer is fitted only on training data
    when used inside the sklearn Pipeline.
    """
    feature_columns = feature_columns or FEATURE_COLUMNS
    numeric_columns = [c for c in NUMERIC_FEATURES if c in feature_columns]
    categorical_columns = [c for c in CATEGORICAL_FEATURES if c in feature_columns]

    numeric_pipeline = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def validate_feature_columns(dataframe):
    """Raise a readable error if required model inputs are missing."""
    missing = [column for column in FEATURE_COLUMNS if column not in dataframe.columns]
    if missing:
        raise ValueError(
            "Missing required feature columns: " + ", ".join(missing)
        )
