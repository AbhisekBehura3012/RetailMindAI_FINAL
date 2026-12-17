from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.Day3_preprocessing import build_preprocessor, load_dataset, split_dataset

MODEL_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

X, y = load_dataset()
X_train, X_test, y_train, y_test = split_dataset(X, y)

print("Dataset loaded successfully!")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

model_configs = {
    "Decision Tree": {
        "classifier": DecisionTreeClassifier(random_state=42),
        "params": {
            "classifier__max_depth": [3, 5, 10, None],
            "classifier__min_samples_split": [2, 10, 20],
            "classifier__min_samples_leaf": [1, 5, 10],
        },
    },
    "Random Forest": {
        "classifier": RandomForestClassifier(random_state=42, n_jobs=-1),
        "params": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [5, 10, None],
            "classifier__min_samples_leaf": [1, 5],
            "classifier__max_features": ["sqrt"],
        },
    },
    "SVM": {
        "classifier": CalibratedClassifierCV(
            estimator=SVC(random_state=42),
            method="sigmoid",
            cv=3,
        ),
        "params": {
            "classifier__estimator__C": [0.1, 1, 10],
            "classifier__estimator__kernel": ["linear", "rbf"],
            "classifier__estimator__gamma": ["scale", "auto"],
        },
    },
}

results = []
best_models = {}

for model_name, config in model_configs.items():
    print("\n" + "=" * 60)
    print("TUNING:", model_name)
    print("=" * 60)

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X_train)),
        ("classifier", config["classifier"]),
    ])

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=config["params"],
        scoring="recall",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        return_train_score=True,
    )
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_models[model_name] = best_model

    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1]
    recall = recall_score(y_test, y_pred, zero_division=0)

    results.append({
        "Model": model_name,
        "Best CV Recall": grid_search.best_score_,
        "Training CV Recall": grid_search.cv_results_["mean_train_score"][grid_search.best_index_],
        "Test Accuracy": accuracy_score(y_test, y_pred),
        "Test Precision": precision_score(y_test, y_pred, zero_division=0),
        "Test Recall": recall,
        "Test ROC-AUC": roc_auc_score(y_test, y_prob),
        "Best Parameters": grid_search.best_params_,
    })

    print("\nBest Parameters:", grid_search.best_params_)
    print("Best Cross-Validation Recall:", round(grid_search.best_score_, 4))
    print("Test Recall:", round(recall, 4))
    print("\nClassification Report:\n", classification_report(y_test, y_pred))

results_df = pd.DataFrame(results)
display_cols = [
    "Model", "Best CV Recall", "Training CV Recall",
    "Test Accuracy", "Test Precision", "Test Recall", "Test ROC-AUC",
]

print("\n\nFINAL TUNING COMPARISON")
print("=" * 80)
print(results_df[display_cols].round(4).to_string(index=False))

champion_name = results_df.sort_values(
    by=["Best CV Recall", "Test ROC-AUC"], ascending=False
).iloc[0]["Model"]

champion_path = MODEL_DIR / f"day3_{champion_name.lower().replace(' ', '_')}_tuned.joblib"
joblib.dump(best_models[champion_name], champion_path)

results_path = OUTPUT_DIR / "day3_tuning_results.csv"
results_df.to_csv(results_path, index=False)

print("\nTUNED CHAMPION:", champion_name)
print("Saved model:", champion_path)
print("Results location:", results_path)
