# Diabetes Prediction - Updated Dataset

This project is adapted to `diabetes_prediction_dataset.csv`.

## Dataset schema

The CSV contains 100,000 rows and these columns:

- `gender`
- `age`
- `hypertension`
- `heart_disease`
- `smoking_history`
- `bmi`
- `HbA1c_level`
- `blood_glucose_level`
- `diabetes` (target: 0 or 1)

The model uses the first eight columns as features and `diabetes` as the target.

## Project structure

```text
ml/
├── diabetes_prediction_dataset.csv
├── preprocessing.py
├── train.py
├── predict.py
├── requirements.txt
├── README.md
├── __init__.py
├── models/
└── evaluation/
```

## Installation

Run these commands from the directory that contains the `ml` folder:

```bash
python -m pip install -r ml/requirements.txt
```

## Train

```bash
python -m ml.train
```

Training does the following:

1. Makes a stratified train/validation/test split.
2. Fits preprocessing only on training data.
3. Trains XGBoost with several `scale_pos_weight` values and no oversampling.
4. Selects a threshold using validation data to target recall >= 0.78 while maximizing precision.
5. Evaluates the selected model once on the untouched test set.
6. Saves the model, selected threshold, and evaluation reports.

Generated files:

- `ml/models/diabetes_xgboost.joblib`
- `ml/models/metadata.json`
- `ml/evaluation/training_comparison.csv`
- `ml/evaluation/final_test_metrics.json`

## Predict

Prepare a CSV containing these eight feature columns (the `diabetes` target is not required):

```text
gender,age,hypertension,heart_disease,smoking_history,bmi,HbA1c_level,blood_glucose_level
```

Then run:

```bash
python -m ml.predict --input ml/new_data.csv
```

Optional output path:

```bash
python -m ml.predict --input ml/new_data.csv --output ml/evaluation/predictions.csv
```

## Important modeling note

`HbA1c_level` and `blood_glucose_level` are direct glycemic measurements and may be strongly related to how the dataset's `diabetes` label was assigned. This can produce very high test scores without necessarily representing early risk prediction. For a genuine *future risk prediction* task, features must be measured before diagnosis and must not include information used to define or confirm the target.

This dataset should be treated as an educational modeling dataset, not a clinical diagnostic tool. A high model score does not establish medical validity.

## Compare with and without laboratory features

To test whether the strong result depends on the direct blood-sugar measurements, run:

```bash
python -m ml.compare_features
```

This trains two XGBoost experiments with the same train/validation/test rows and the same settings:

- `full_features`: all eight input features.
- `without_lab_features`: excludes `HbA1c_level` and `blood_glucose_level`.

Both experiments select `scale_pos_weight` and the decision threshold using validation data only. The test set is shared and held out for final evaluation. Outputs:

- `ml/models/full_features.joblib`
- `ml/models/without_lab_features.joblib`
- `ml/models/*_metadata.json`
- `ml/evaluation/feature_experiment_comparison.csv`
- `ml/evaluation/feature_experiment_test_metrics.json`
- `ml/evaluation/feature_experiment_candidates.csv`

The no-lab model is an experiment, not a claim that its inputs are sufficient for clinical diagnosis.

## Predict with a comparison model

After running `python -m ml.compare_features`, select a model:

```bash
# Uses all eight features, including HbA1c and blood glucose
python -m ml.predict --input ml/new_data.csv --experiment full_features

# Uses six features and does not require HbA1c or blood glucose
python -m ml.predict --input ml/new_data_without_labs.csv --experiment without_lab_features
```

The input CSV for `without_lab_features` must contain: `age,hypertension,heart_disease,bmi,gender,smoking_history`.
