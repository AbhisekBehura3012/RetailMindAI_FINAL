from pathlib import Path
import sys
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.Day3_preprocessing import load_dataset, split_dataset

MODEL_PATH = ROOT_DIR / "models" / "day4_xgboost_ensemble.joblib"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "day4_production_predictions.csv"

model = joblib.load(MODEL_PATH)
print("Production model loaded successfully!")

X, y = load_dataset()
_, X_test, _, _ = split_dataset(X, y)

sample = X_test.head(5)
predictions = model.predict(sample)
probabilities = model.predict_proba(sample)[:, 1]

print("\nCUSTOMER CHURN PREDICTIONS")
print("=" * 50)

prediction_rows = []
for i, (prediction, probability) in enumerate(zip(predictions, probabilities), start=1):
    churn_status = "Yes" if prediction == 1 else "No"
    prob_rounded = round(float(probability), 4)

    print(f"\nCustomer {i}")
    print("Predicted Churn:", churn_status)
    print("Churn Probability:", prob_rounded)

    prediction_rows.append({
        "Customer": i,
        "Predicted_Churn": churn_status,
        "Churn_Probability": prob_rounded,
    })

pd.DataFrame(prediction_rows).to_csv(OUTPUT_PATH, index=False)
print("\nPredictions saved:", OUTPUT_PATH)
print("\nProduction model verification completed!")
