"""
Day 10 – Seq2Seq & Attention Forecasting
Multi-horizon demand forecasting (8 past weeks -> 4 future weeks) with Bahdanau attention.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
try:
    import seaborn as sns
    HAS_SEABORN = True
except ImportError:
    HAS_SEABORN = False

import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.layers import Dense, Input, LSTM
from tensorflow.keras.models import Model, Sequential

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "output"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "day10_seq2seq_demand_forecaster.keras"
FORECAST_PLOT = OUTPUT_DIR / "day10_seq2seq_forecast_plot.png"
ATTENTION_PLOT = OUTPUT_DIR / "day10_attention_weights.png"

np.random.seed(42)
tf.random.set_seed(42)

print("Step 1: Generating synthetic data and shaping for Seq2Seq ...")
weeks = 104
trend = np.linspace(5000, 7000, weeks)
seasonal = 1500 * np.sin(2 * np.pi * np.arange(weeks) / 52)
noise = np.random.normal(0, 300, weeks)
sales = (trend + seasonal + noise).reshape(-1, 1)

scaler = MinMaxScaler()
sales_scaled = scaler.fit_transform(sales)

ENCODER_LEN = 8
DECODER_LEN = 4

X_enc, Y_dec = [], []
for i in range(ENCODER_LEN, len(sales_scaled) - DECODER_LEN + 1):
    X_enc.append(sales_scaled[i - ENCODER_LEN : i, 0])
    Y_dec.append(sales_scaled[i : i + DECODER_LEN, 0])

X_enc = np.array(X_enc).reshape(-1, ENCODER_LEN, 1)
Y_dec = np.array(Y_dec)

TEST_SIZE = 10
X_train, X_test = X_enc[:-TEST_SIZE], X_enc[-TEST_SIZE:]
Y_train, Y_test = Y_dec[:-TEST_SIZE], Y_dec[-TEST_SIZE:]
print(f"  Train samples: {len(X_train)} | Test samples: {len(X_test)}")

print("Step 2: Building Seq2Seq + Attention model ...")


class BahdanauAttention(tf.keras.layers.Layer):
    """Additive attention returning a context vector and per-step weights."""

    def __init__(self, units, **kwargs):
        super().__init__(**kwargs)
        self.W = Dense(units, use_bias=False)
        self.V = Dense(1, use_bias=False)

    def call(self, encoder_output):
        score = self.V(tf.keras.activations.tanh(self.W(encoder_output)))
        weights = tf.keras.activations.softmax(score, axis=1)
        context = tf.keras.ops.sum(weights * encoder_output, axis=1)
        return context, tf.keras.ops.squeeze(weights, axis=-1)


enc_input = Input(shape=(ENCODER_LEN, 1), name="encoder_input")
enc_output = LSTM(32, return_sequences=True, name="encoder_lstm")(enc_input)
context, attn_w = BahdanauAttention(16, name="attention_layer")(enc_output)
dec_hidden = Dense(64, activation="relu", name="dec_hidden")(context)
dec_out = Dense(DECODER_LEN, name="dec_output")(dec_hidden)

train_model = Model(inputs=enc_input, outputs=dec_out, name="day10_train_model")
train_model.compile(optimizer="adam", loss="mse")
train_model.summary()

# Separate inference model exposes attention weights alongside forecasts.
pred_model = Model(inputs=enc_input, outputs=[dec_out, attn_w], name="day10_seq2seq_attention")

print("Step 3: Training Seq2Seq model ...")
train_model.fit(X_train, Y_train, epochs=50, batch_size=8, validation_split=0.1, verbose=1)

Y_pred_sc, attn_w_all = pred_model.predict(X_test)
Y_pred = np.hstack([scaler.inverse_transform(Y_pred_sc[:, i : i + 1]) for i in range(DECODER_LEN)])
Y_true = np.hstack([scaler.inverse_transform(Y_test[:, i : i + 1]) for i in range(DECODER_LEN)])

mae_seq2seq = mean_absolute_error(Y_true.flatten(), Y_pred.flatten())
rmse_seq2seq = np.sqrt(mean_squared_error(Y_true.flatten(), Y_pred.flatten()))

# Compare against a Day 9 single-step LSTM trained on the same series.
X1, y1 = [], []
for i in range(ENCODER_LEN, len(sales_scaled)):
    X1.append(sales_scaled[i - ENCODER_LEN : i, 0])
    y1.append(sales_scaled[i, 0])
X1 = np.array(X1).reshape(-1, ENCODER_LEN, 1)
y1 = np.array(y1)

day9_model = Sequential([LSTM(32, input_shape=(ENCODER_LEN, 1)), Dense(1)])
day9_model.compile(optimizer="adam", loss="mse")
day9_model.fit(X1[:-TEST_SIZE], y1[:-TEST_SIZE], epochs=30, batch_size=8, verbose=0)
y1_pred = scaler.inverse_transform(day9_model.predict(X1[-TEST_SIZE:]))
y1_true = scaler.inverse_transform(y1[-TEST_SIZE:].reshape(-1, 1))
mae_day9 = mean_absolute_error(y1_true, y1_pred)

print(f"\n  Day 9 single-step MAE : {mae_day9:.2f}")
print(f"  Day 10 multi-step MAE : {mae_seq2seq:.2f} (4 future weeks)")
print(f"  Day 10 multi-step RMSE: {rmse_seq2seq:.2f}")

print("Step 4: Saving forecast plot and attention weights ...")
fig, ax = plt.subplots(figsize=(10, 4))
x_ticks = range(len(Y_true))
ax.plot(x_ticks, Y_true[:, 0], label="Actual (week+1)", marker="o", color="steelblue")
ax.plot(x_ticks, Y_pred[:, 0], label="Predicted (week+1)", marker="x", color="tomato", ls="--")
ax.plot(x_ticks, Y_true[:, 3], label="Actual (week+4)", marker="s", color="green", alpha=0.6)
ax.plot(x_ticks, Y_pred[:, 3], label="Predicted (week+4)", marker="+", color="orange", ls="--", alpha=0.6)
ax.set_title(f"Day 10 – Seq2Seq Multi-Step Forecast | MAE={mae_seq2seq:.0f}")
ax.set_xlabel("Test Sample Index")
ax.set_ylabel("Weekly Sales")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FORECAST_PLOT, dpi=100)
plt.close()

attn_weights = np.array(attn_w_all[:5])
x_labels = [f"w-{ENCODER_LEN - i}" for i in range(ENCODER_LEN)]
y_labels = [f"Sample {i + 1}" for i in range(5)]

fig, ax = plt.subplots(figsize=(8, 4))
if HAS_SEABORN:
    sns.heatmap(attn_weights, annot=True, fmt=".2f", xticklabels=x_labels, yticklabels=y_labels, cmap="YlOrRd", ax=ax)
else:
    im = ax.imshow(attn_weights, aspect="auto", cmap="YlOrRd")
    fig.colorbar(im, ax=ax)
    ax.set_xticks(range(ENCODER_LEN))
    ax.set_xticklabels(x_labels)
    ax.set_yticks(range(5))
    ax.set_yticklabels(y_labels)
    for r in range(attn_weights.shape[0]):
        for c in range(attn_weights.shape[1]):
            ax.text(c, r, f"{attn_weights[r, c]:.2f}", ha="center", va="center", fontsize=7)

ax.set_title("Day 10 – Attention Weights (which past weeks matter most?)")
ax.set_xlabel("Past Week (w-8 = oldest, w-1 = most recent)")
plt.tight_layout()
plt.savefig(ATTENTION_PLOT, dpi=100)
plt.close()

pred_model.save(MODEL_PATH)
print("\n=== Day 10 Complete ===")
print(f"  Day 9 single-step MAE : {mae_day9:.2f}")
print(f"  Day 10 multi-step MAE : {mae_seq2seq:.2f}")
print(f"  Day 10 RMSE           : {rmse_seq2seq:.2f}")
print(f"  Plots : {FORECAST_PLOT}, {ATTENTION_PLOT}")
print(f"  Model : {MODEL_PATH}")
