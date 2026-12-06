
import pandas as pd
import numpy as np
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    recall_score,
    precision_score,
    f1_score
)

import matplotlib.pyplot as plt


# ==================================
# 1. Load Dataset
# ==================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cdc_diabetes.csv"

df = pd.read_csv(DATA_PATH)

print("Original Shape:", df.shape)


# ==================================
# 2. Data Inspection
# ==================================

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicates:")
print(df.duplicated().sum())

# Keep duplicates for now.
# Identical survey responses do not necessarily
# represent the same person.


# ==================================
# 3. Validate Values
# ==================================

binary_columns = [
    'HighBP', 'HighChol', 'CholCheck', 'Smoker',
    'Stroke', 'HeartDiseaseorAttack', 'PhysActivity',
    'Fruits', 'Veggies', 'HvyAlcoholConsump',
    'AnyHealthcare', 'NoDocbcCost', 'DiffWalk',
    'Sex', 'Diabetes_binary'
]

valid_ranges = {
    'BMI': (12, 98),
    'GenHlth': (1, 5),
    'MentHlth': (0, 30),
    'PhysHlth': (0, 30),
    'Age': (1, 13),
    'Education': (1, 6),
    'Income': (1, 8)
}

# Convert invalid values into NaN
for col, (low, high) in valid_ranges.items():

    df.loc[
        ~df[col].between(low, high),
        col
    ] = np.nan


for col in binary_columns:

    df.loc[
        ~df[col].isin([0, 1]),
        col
    ] = np.nan


# Remove rows with missing target
df = df.dropna(subset=['Diabetes_binary'])

print("\nShape after validation:", df.shape)


# ==================================
# 4. Separate Features and Target
# ==================================

X = df.drop('Diabetes_binary', axis=1)

y = df['Diabetes_binary'].astype(int)


# ==================================
# 5. Train-Test Split
# ==================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# ==================================
# 6. Check Class Imbalance
# ==================================

print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTraining Class Percentages:")
print(y_train.value_counts(normalize=True) * 100)


# ==================================
# 7. Define Feature Groups
# ==================================

continuous_columns = [
    'BMI',
    'MentHlth',
    'PhysHlth'
]

discrete_columns = [
    col for col in X.columns
    if col not in continuous_columns
]


# ==================================
# 8. Missing Values Imputation
# ==================================

continuous_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median'))
])

discrete_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent'))
])

preprocessor = ColumnTransformer([
    ('continuous', continuous_pipeline, continuous_columns),
    ('discrete', discrete_pipeline, discrete_columns)
])


# ==================================
# 9. Random Forest Model
# ==================================

model = RandomForestClassifier(
    n_estimators=200,
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)


# ==================================
# 10. Complete Pipeline
# ==================================

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', model)
])


# ==================================
# 11. Train Model
# ==================================

pipeline.fit(X_train, y_train)


# ==================================
# 12. Predictions
# ==================================

y_pred = pipeline.predict(X_test)


# ==================================
# 13. Model Evaluation
# ==================================

accuracy = accuracy_score(y_test, y_pred)

precision = precision_score(y_test, y_pred)

recall = recall_score(y_test, y_pred)

f1 = f1_score(y_test, y_pred)

print("\n========== MODEL RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['No Diabetes', 'Diabetes']
)

disp.plot(cmap='Blues')
plt.title("Random Forest Confusion Matrix")
plt.show()


print("\nPreprocessing and Training Completed!")
