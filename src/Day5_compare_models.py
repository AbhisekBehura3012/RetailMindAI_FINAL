from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tensorflow import keras

from src.Day3_preprocessing import evaluate_classification, load_dataset, split_dataset

MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

X, y = load_dataset()
_, X_test, _, y_test = split_dataset(X, y)
y_test = np.asarray(y_test)

ann_model = keras.models.load_model(MODELS_DIR / "day5_churn_ann.keras")
preprocessing_objects = joblib.load(MODELS_DIR / "day5_churn_ann_preprocessing.joblib")

X_test_engineered = preprocessing_objects["feature_engineer"].transform(X_test)
X_test_processed = preprocessing_objects["preprocessor"].transform(X_test_engineered)
if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()
X_test_processed = np.asarray(X_test_processed, dtype=np.float32)

ann_prob = ann_model.predict(X_test_processed, verbose=0).ravel()
ann_pred = (ann_prob >= 0.5).astype(int)

xgb_model = joblib.load(MODELS_DIR / "day4_xgboost_ensemble.joblib")
xgb_pred = xgb_model.predict(X_test)
xgb_prob = xgb_model.predict_proba(X_test)[:, 1]


def evaluate_model(name, y_true, y_pred, y_prob):
    return evaluate_classification(name, y_true, y_pred, y_prob, include_f1=True)


comparison = pd.DataFrame([
    evaluate_model("Day 4 XGBoost", y_test, xgb_pred, xgb_prob),
    evaluate_model("Day 5 ANN", y_test, ann_pred, ann_prob),
])

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

RESULTS_PATH = OUTPUT_DIR / "day5_model_comparison.csv"
comparison.to_csv(RESULTS_PATH, index=False)

best_model = comparison.loc[comparison["Recall"].idxmax()]
print("\n========== BEST MODEL BY RECALL ==========")
print("Model:", best_model["Model"])
print("Recall:", round(best_model["Recall"], 4))
print("\nComparison saved successfully!")
