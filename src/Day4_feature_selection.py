from pathlib import Path
import sys
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.Day3_preprocessing import (
    build_preprocessor,
    evaluate_classification,
    load_dataset,
    split_dataset,
)
from src.Day4_feature_engineering import CustomerFeatureEngineer

X, y = load_dataset()
X_train, X_test, y_train, y_test = split_dataset(X, y)

print("Dataset loaded successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Build the preprocessor on engineered columns so numerical/categorical lists match.
X_train_engineered = CustomerFeatureEngineer().fit_transform(X_train)
preprocessor = build_preprocessor(X_train_engineered)

pipeline_without_selection = Pipeline([
    ("feature_engineering", CustomerFeatureEngineer()),
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=2000)),
])

pipeline_with_selection = Pipeline([
    ("feature_engineering", CustomerFeatureEngineer()),
    ("preprocessor", preprocessor),
    ("feature_selection", SelectKBest(score_func=f_classif, k=20)),
    ("classifier", LogisticRegression(max_iter=2000)),
])

models = {
    "Without Feature Selection": pipeline_without_selection,
    "With Feature Selection": pipeline_with_selection,
}

results = []
for model_name, model in models.items():
    print("\n" + "=" * 60)
    print("MODEL:", model_name)
    print("=" * 60)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = evaluate_classification(model_name, y_test, y_pred, y_prob)
    results.append(metrics)

    for key in ["Accuracy", "Precision", "Recall", "ROC-AUC"]:
        print(f"{key:<10}: {metrics[key]:.4f}")

results_df = pd.DataFrame(results)
print("\n\nFEATURE SELECTION COMPARISON")
print("=" * 70)
print(results_df.round(4).to_string(index=False))

selector = pipeline_with_selection.named_steps["feature_selection"]
print("\nTotal transformed features:", len(selector.get_support()))
print("Selected features:", selector.get_support().sum())

OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "day4_feature_selection_results.csv"
results_df.to_csv(OUTPUT_PATH, index=False)
print("Feature selection results saved:", OUTPUT_PATH)
print("\nFeature selection analysis completed!")
