import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class CustomerFeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X["tenure_group"] = pd.cut(
            X["tenure"],
            bins=[-1, 12, 48, float("inf")],
            labels=["New", "Medium", "Long"],
        )

        # Replace 0 tenure with NaN so new customers don't cause division-by-zero.
        X["avg_monthly_charge"] = X["TotalCharges"] / X["tenure"].replace(0, float("nan"))

        service_columns = [
            "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
            "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
        ]
        X["num_services"] = (X[service_columns] == "Yes").sum(axis=1)
        X["is_month_to_month"] = (X["Contract"] == "Month-to-month").astype(int)
        X["has_support_service"] = (
            (X["TechSupport"] == "Yes") | (X["OnlineSecurity"] == "Yes")
        ).astype(int)
        X["has_online_service"] = (
            X["InternetService"].notna() & (X["InternetService"] != "No")
        ).astype(int)

        return X


if __name__ == "__main__":
    from pathlib import Path
    import sys

    ROOT_DIR = Path(__file__).resolve().parent.parent
    if str(ROOT_DIR) not in sys.path:
        sys.path.insert(0, str(ROOT_DIR))

    from src.Day3_preprocessing import load_dataset

    X, _ = load_dataset()
    X_engineered = CustomerFeatureEngineer().fit_transform(X)

    new_features = [
        "tenure_group", "avg_monthly_charge", "num_services",
        "is_month_to_month", "has_support_service", "has_online_service",
    ]
    print("Original dataset shape:", X.shape)
    print("Engineered dataset shape:", X_engineered.shape)
    print("\nNewly created features:\n", X_engineered[new_features].head())

    OUTPUT_DIR = ROOT_DIR / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH = OUTPUT_DIR / "day4_feature_engineering_preview.csv"
    X_engineered[new_features].head(20).to_csv(OUTPUT_PATH, index=False)
    print("Preview saved:", OUTPUT_PATH)
    print("\nFeature engineering completed successfully!")
