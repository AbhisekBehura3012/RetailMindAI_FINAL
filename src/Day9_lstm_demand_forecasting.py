"""
Day 9 – RNN / LSTM – Demand Forecasting
Forecast weekly store demand with an LSTM using synthetic Rossmann-style sales data.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.models import Sequential

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "day9_lstm_demand_forecaster.keras"
OUTPUT_PATH = OUTPUT_DIR / "day9_lstm_forecast_plot.png"

np.random.seed(42)
tf.random.set_seed(42)

print("Step 1: Generating synthetic weekly store sales data ...")
weeks = 104
dates = pd.date_range(start="2022-01-03", periods=weeks, freq="W")
trend = np.linspace(5000, 7000, weeks)
seasonal = 1500 * np.sin(2 * np.pi * np.arange(weeks) / 52)
noise = np.random.normal(0, 300, weeks)
df = pd.DataFrame({"Date": dates, "Sales": trend + seasonal + noise}).set_index("Date")

print(f"  Weeks of data: {len(df)} | Sales range: {df['Sales'].min():.0f} – {df['Sales'].max():.0f}")

print("Step 2: Creating supervised windows (look-back=8 weeks -> predict next week) ...")
LOOK_BACK = 8
scaler = MinMaxScaler()
sales_scaled = scaler.fit_transform(df[["Sales"]].values)

X, y = [], []
for i in range(LOOK_BACK, len(sales_scaled)):
    X.append(sales_scaled[i - LOOK_BACK : i, 0])
    y.append(sales_scaled[i, 0])

X = np.array(X).reshape(-1, LOOK_BACK, 1)
y = np.array(y)

TEST_SIZE = 12
X_train, X_test = X[:-TEST_SIZE], X[-TEST_SIZE:]
y_train, y_test = y[:-TEST_SIZE], y[-TEST_SIZE:]
print(f"  Train samples: {len(X_train)} | Test samples: {len(X_test)}")

print("Step 3: Building and training LSTM model ...")
model = Sequential([
    LSTM(32, input_shape=(LOOK_BACK, 1)),
    Dense(1),
], name="day9_lstm_demand_forecaster")
model.compile(optimizer="adam", loss="mse")
model.summary()

model.fit(X_train, y_train, epochs=30, batch_size=8, validation_split=0.1, verbose=1)

print("Step 4: Evaluating model ...")
y_pred_scaled = model.predict(X_test).reshape(-1, 1)
y_pred = scaler.inverse_transform(y_pred_scaled).flatten()
y_true = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()

mae = mean_absolute_error(y_true, y_pred)
rmse = np.sqrt(mean_squared_error(y_true, y_pred))
print(f"  Test MAE: {mae:.2f} | Test RMSE: {rmse:.2f}")

test_dates = df.index[-TEST_SIZE:]
fig, axes = plt.subplots(2, 1, figsize=(10, 8))

axes[0].plot(df.index, df["Sales"], label="Full Sales Series", color="steelblue")
axes[0].axvspan(test_dates[0], test_dates[-1], alpha=0.15, color="orange", label="Test Window")
axes[0].set_title("Day 9 – Weekly Store Sales (Synthetic Rossmann-style Data)")
axes[0].set_ylabel("Sales")
axes[0].legend()
axes[0].grid(True, alpha=0.3)

axes[1].plot(test_dates, y_true, label="Actual", marker="o", color="steelblue")
axes[1].plot(test_dates, y_pred, label="Predicted", marker="x", color="tomato", linestyle="--")
axes[1].set_title(f"LSTM Forecast vs Actual | MAE={mae:.0f} RMSE={rmse:.0f}")
axes[1].set_ylabel("Weekly Sales")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_PATH, dpi=100)
plt.close()

model.save(MODEL_PATH)
print(f"\n=== Day 9 Complete ===")
print(f"  MAE: {mae:.2f} | RMSE: {rmse:.2f}")
print(f"  Plot : {OUTPUT_PATH}")
print(f"  Model: {MODEL_PATH}")
