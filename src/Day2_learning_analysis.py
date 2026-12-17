from pathlib import Path
import sys
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.model_selection import StratifiedKFold, learning_curve

from src.Day3_preprocessing import load_dataset, split_dataset

OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ROOT_DIR / "models" / "day3_random_forest_tuned.joblib"
OUTPUT_PATH = OUTPUT_DIR / "day2_learning_curve.png"
RESULTS_PATH = OUTPUT_DIR / "day2_learning_curve_results.csv"

X, y = load_dataset()
X_train, X_test, y_train, y_test = split_dataset(X, y)

model = joblib.load(MODEL_PATH)
print("Champion model loaded successfully!")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
train_sizes, train_scores, validation_scores = learning_curve(
    estimator=model,
    X=X_train,
    y=y_train,
    train_sizes=[0.1, 0.3, 0.5, 0.7, 1.0],
    cv=cv,
    scoring="recall",
    n_jobs=-1,
)

train_mean = train_scores.mean(axis=1)
validation_mean = validation_scores.mean(axis=1)

print("\nLearning Curve Results")
for size, train_score, val_score in zip(train_sizes, train_mean, validation_mean):
    print(f"Training Size: {size:4d} | Training Recall: {train_score:.4f} | Validation Recall: {val_score:.4f}")

plt.figure(figsize=(9, 6))
plt.plot(train_sizes, train_mean, marker="o", label="Training Recall")
plt.plot(train_sizes, validation_mean, marker="o", label="Validation Recall")
plt.xlabel("Number of Training Samples")
plt.ylabel("Recall")
plt.title("Learning Curve - Tuned Random Forest")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_PATH)
plt.close()

pd.DataFrame({
    "Training Size": train_sizes,
    "Training Recall": train_mean,
    "Validation Recall": validation_mean,
}).to_csv(RESULTS_PATH, index=False)

print("\nLearning curve saved:", OUTPUT_PATH)
print("Learning curve results saved:", RESULTS_PATH)
