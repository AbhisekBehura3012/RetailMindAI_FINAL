from pathlib import Path
import joblib
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "day1_logistic_regression_churn.joblib"
OUTPUT_DIR = ROOT_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "day1_sample_prediction.csv"

model = joblib.load(MODEL_PATH)
print("Model loaded successfully!")


def predict(customer_data):
    customer_df = pd.DataFrame([customer_data])
    prediction = model.predict(customer_df)[0]
    probability = model.predict_proba(customer_df)[0][1]

    return {
        "prediction": "Yes" if prediction == 1 else "No",
        "churn_probability": round(float(probability), 4),
    }


if __name__ == "__main__":
    customer = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.50,
        "TotalCharges": 141.00,
    }

    result = predict(customer)
    pd.DataFrame([result]).to_csv(OUTPUT_PATH, index=False)

    print("\n========== CUSTOMER PREDICTION ==========")
    print(result)
    print("Prediction saved:", OUTPUT_PATH)
