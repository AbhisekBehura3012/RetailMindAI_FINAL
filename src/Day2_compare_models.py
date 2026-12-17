from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.Day3_preprocessing import (
    build_preprocessor,
    evaluate_classification,
    load_dataset,
    split_dataset,
)

X, y = load_dataset()
X_train, X_test, y_train, y_test = split_dataset(X, y)

print("Dataset loaded successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "SVM": SVC(kernel="rbf", probability=True, random_state=42),
}

results = []
trained_models = {}

for model_name, classifier in models.items():
    print(f"\nTraining {model_name}...")
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", classifier),
    ])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    results.append(evaluate_classification(model_name, y_test, y_pred, y_prob))
    trained_models[model_name] = pipeline

    print(f"{model_name} training completed!")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

results_df = pd.DataFrame(results)

OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
baseline_path = OUTPUT_DIR / "day1_baseline_results.csv"

if baseline_path.exists():
    baseline = pd.read_csv(baseline_path)
else:
    baseline = pd.DataFrame([{
        "Model": "Logistic Regression (Day 1)",
        "Accuracy": 0.8055358410220014,
        "Precision": 0.6572327044025157,
        "Recall": 0.5588235294117647,
        "ROC-AUC": 0.8418610659019866,
    }])

comparison_df = pd.concat([baseline, results_df], ignore_index=True)

print("\n========== MODEL COMPARISON ==========")
print(comparison_df.to_string(
    index=False,
    formatters={col: "{:.4f}".format for col in ["Accuracy", "Precision", "Recall", "ROC-AUC"]},
))

# Prioritise churn recall, using ROC-AUC and precision as tie-breakers.
champion_name = max(results, key=lambda r: (r["Recall"], r["ROC-AUC"], r["Precision"]))["Model"]
champion_model = trained_models[champion_name]
champion_metrics = results_df[results_df["Model"] == champion_name].iloc[0]

print("\n========== CHAMPION MODEL ==========")
print("Selected model:", champion_name)
for metric in ["Accuracy", "Precision", "Recall", "ROC-AUC"]:
    print(f"{metric}: {champion_metrics[metric]:.4f}")

MODEL_DIR = ROOT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / f"day2_{champion_name.lower().replace(' ', '_')}_champion.joblib"
joblib.dump(champion_model, MODEL_PATH)

RESULTS_PATH = OUTPUT_DIR / "day2_model_comparison.csv"
comparison_df.to_csv(RESULTS_PATH, index=False)

print("\nChampion model saved:", MODEL_PATH)
print("Comparison results saved:", RESULTS_PATH)
print("\nDAY 2 MODEL COMPARISON COMPLETED!")
