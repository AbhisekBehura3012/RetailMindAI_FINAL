from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.utils.class_weight import compute_class_weight
from tensorflow import keras
from tensorflow.keras import layers

from src.Day3_preprocessing import (
    build_preprocessor,
    evaluate_classification,
    load_dataset,
    split_dataset,
)
from src.Day4_feature_engineering import CustomerFeatureEngineer

np.random.seed(42)
tf.random.set_seed(42)

MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

X, y = load_dataset()
print("Dataset loaded:", X.shape)

X_train, X_test, y_train, y_test = split_dataset(X, y)
print("Training records:", len(X_train))
print("Testing records:", len(X_test))

feature_engineer = CustomerFeatureEngineer()
X_train_engineered = feature_engineer.fit_transform(X_train)
X_test_engineered = feature_engineer.transform(X_test)

preprocessor = build_preprocessor(X_train_engineered)
X_train_processed = preprocessor.fit_transform(X_train_engineered)
X_test_processed = preprocessor.transform(X_test_engineered)

if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()
if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

X_train_processed = np.asarray(X_train_processed, dtype=np.float32)
X_test_processed = np.asarray(X_test_processed, dtype=np.float32)
y_train_array = np.asarray(y_train, dtype=np.float32)
y_test_array = np.asarray(y_test, dtype=np.float32)

print("Processed training shape:", X_train_processed.shape)

classes = np.unique(y_train_array)
weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train_array)
class_weights = {int(cls): float(weight) for cls, weight in zip(classes, weights)}
print("Class weights:", class_weights)

model = keras.Sequential([
    layers.Input(shape=(X_train_processed.shape[1],)),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(64, activation="relu"),
    layers.Dropout(0.2),
    layers.Dense(32, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss="binary_crossentropy",
    metrics=["accuracy", keras.metrics.AUC(name="auc")],
)
model.summary()

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=5, restore_best_weights=True
)
history = model.fit(
    X_train_processed,
    y_train_array,
    epochs=50,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stopping],
    class_weight=class_weights,
    verbose=1,
)

y_prob = model.predict(X_test_processed).ravel()
y_pred = (y_prob >= 0.5).astype(int)
metrics = evaluate_classification("Day 5 ANN", y_test_array, y_pred, y_prob, include_f1=True)

print("\n========== ANN MODEL RESULTS ==========")
for key in ("Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"):
    print(f"{key + ':':<10} {metrics[key]:.4f}")

MODEL_PATH = MODELS_DIR / "day5_churn_ann.keras"
PREPROCESSING_PATH = MODELS_DIR / "day5_churn_ann_preprocessing.joblib"
HISTORY_PATH = OUTPUT_DIR / "day5_ann_training_history.npz"
RESULTS_PATH = OUTPUT_DIR / "day5_ann_results.csv"

model.save(MODEL_PATH)
joblib.dump({"feature_engineer": feature_engineer, "preprocessor": preprocessor}, PREPROCESSING_PATH)

np.savez(
    HISTORY_PATH,
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    accuracy=history.history["accuracy"],
    val_accuracy=history.history["val_accuracy"],
)

pd.DataFrame([metrics]).to_csv(RESULTS_PATH, index=False)

print("\nANN model saved:", MODEL_PATH)
print("Preprocessing objects saved:", PREPROCESSING_PATH)
print("Training history saved:", HISTORY_PATH)
print("ANN evaluation results saved:", RESULTS_PATH)
