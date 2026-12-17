from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.Day3_preprocessing import (
    build_preprocessor,
    evaluate_classification,
    load_dataset,
    split_dataset,
)
from src.Day4_feature_engineering import CustomerFeatureEngineer

MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

X, y = load_dataset()
X_train, X_test, y_train, y_test = split_dataset(X, y)

print("Dataset loaded successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

negative_count = (y_train == 0).sum()
positive_count = (y_train == 1).sum()
scale_pos_weight = negative_count / positive_count

print("\nClass distribution:")
print("Non-churn customers:", negative_count)
print("Churn customers:", positive_count)
print("XGBoost scale_pos_weight:", round(scale_pos_weight, 2))

X_engineered = CustomerFeatureEngineer().fit_transform(X_train)
preprocessor = build_preprocessor(X_engineered)

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    ),
    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    ),
}

results = []
trained_models = {}

for model_name, classifier in models.items():
    print("\n" + "=" * 60)
    print("TRAINING:", model_name)
    print("=" * 60)

    pipeline = Pipeline([
        ("feature_engineering", CustomerFeatureEngineer()),
        ("preprocessor", preprocessor),
        ("classifier", classifier),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    metrics = evaluate_classification(model_name, y_test, y_pred, y_prob, include_f1=True)
    results.append(metrics)
    trained_models[model_name] = pipeline

    for key in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]:
        print(f"{key:<10}: {metrics[key]:.4f}")

results_df = pd.DataFrame(results)
print("\n\nENSEMBLE MODEL COMPARISON")
print("=" * 80)
print(results_df.round(4).to_string(index=False))

RESULTS_PATH = OUTPUT_DIR / "day4_model_comparison.csv"
results_df.to_csv(RESULTS_PATH, index=False)

champion_name = results_df.sort_values(by=["Recall", "ROC-AUC"], ascending=False).iloc[0]["Model"]
MODEL_PATH = MODEL_DIR / f"day4_{champion_name.lower().replace(' ', '_')}_ensemble.joblib"
joblib.dump(trained_models[champion_name], MODEL_PATH)

print("\nDay 4 Champion:", champion_name)
print("Saved model:", MODEL_PATH)
print("Saved results:", RESULTS_PATH)
print("\nEnsemble training completed successfully!")
