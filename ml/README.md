# ml/ - Machine Learning component

## Purpose
Classifier predicting a diabetes-related risk category from health indicators (CDC Diabetes Health Indicators dataset in `data/ml/`).

## Expected files
`preprocessing.py`, `train.py`, `predict.py` (exposes `predict_diabetes_risk`), `models/` (saved model), `evaluation/` (metrics, plots)

## Rules
Independent of Ollama, ChromaDB, Neo4j. Testable alone via `tests/test_ml/`. Follow the interface contracts in the root `README.md`.
