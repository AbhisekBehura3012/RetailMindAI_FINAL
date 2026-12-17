from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline

from src.Day3_preprocessing import (
    build_preprocessor,
    evaluate_classification,
    load_dataset,
    split_dataset,
)

X, y = load_dataset()
print("Dataset loaded:", X.shape)

X_train, X_test, y_train, y_test = split_dataset(X, y)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

model_pipeline = Pipeline([
    ("preprocessor", build_preprocessor(X_train)),
    ("classifier", LogisticRegression(max_iter=1000)),
])

print("\nTraining Logistic Regression...")
model_pipeline.fit(X_train, y_train)
print("Training completed!")

y_pred = model_pipeline.predict(X_test)
y_prob = model_pipeline.predict_proba(X_test)[:, 1]
metrics = evaluate_classification("Logistic Regression (Day 1)", y_test, y_pred, y_prob)

print("\n========== DAY 1 BASELINE ==========")
for key in ("Accuracy", "Precision", "Recall", "ROC-AUC"):
    print(f"{key:<9}: {metrics[key]:.4f}")
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "day1_logistic_regression_churn.joblib"
RESULTS_PATH = OUTPUT_DIR / "day1_baseline_results.csv"

joblib.dump(model_pipeline, MODEL_PATH)
pd.DataFrame([metrics]).to_csv(RESULTS_PATH, index=False)

print("\nBaseline model saved successfully!")
print("Model location:", MODEL_PATH)
print("Results location:", RESULTS_PATH)
