from pathlib import Path
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_dataset():
    df = pd.read_csv(DATA_PATH)
    # Blank strings in TotalCharges become NaN and are handled by the imputer.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    X = df.drop(columns=["customerID", "Churn"])
    y = df["Churn"].map({"No": 0, "Yes": 1})
    return X, y


def split_dataset(X, y):
    # Stratify to preserve the ~26.5% churn class ratio in both splits.
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def build_preprocessor(X):
    numerical_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features),
    ])


def evaluate_classification(name, y_true, y_pred, y_prob, include_f1=False):
    """Compute standard binary classification metrics for churn models."""
    metrics = {
        "Model": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
    }
    if include_f1:
        metrics["F1 Score"] = f1_score(y_true, y_pred, zero_division=0)
    metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
    return metrics


if __name__ == "__main__":
    X, y = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    preprocessor = build_preprocessor(X_train)

    print("Dataset loaded successfully!")
    print("Original features:", X.shape)
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Training target distribution:\n", y_train.value_counts())
    print("\nPreprocessor created successfully!")
    print("Numerical features:", X_train.select_dtypes(include=["number"]).columns.tolist())
    print("Categorical features:", X_train.select_dtypes(exclude=["number"]).columns.tolist())
