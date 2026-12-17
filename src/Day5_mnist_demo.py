from pathlib import Path
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

(X_train, y_train), (X_test, y_test) = keras.datasets.mnist.load_data()
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0

model = keras.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(10, activation="softmax"),
])

model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss", patience=3, restore_best_weights=True
)
history = model.fit(
    X_train, y_train, epochs=15, batch_size=32, validation_split=0.2, callbacks=[early_stopping]
)

test_loss, test_accuracy = model.evaluate(X_test, y_test)
print("\nMNIST Test Loss:", test_loss)
print("MNIST Test Accuracy:", test_accuracy)

predictions = model.predict(X_test[:5])
sample_rows = []
for i, prediction in enumerate(predictions):
    predicted_digit = int(prediction.argmax())
    actual_digit = int(y_test[i])
    print(f"Image {i + 1}: Actual = {actual_digit}, Predicted = {predicted_digit}")
    sample_rows.append({
        "Sample": i + 1,
        "Actual_Digit": actual_digit,
        "Predicted_Digit": predicted_digit,
        "Test_Loss": float(test_loss),
        "Test_Accuracy": float(test_accuracy),
    })

MODEL_PATH = MODELS_DIR / "day5_mnist_ann.keras"
OUTPUT_PATH = OUTPUT_DIR / "day5_mnist_results.csv"

model.save(MODEL_PATH)
pd.DataFrame(sample_rows).to_csv(OUTPUT_PATH, index=False)

print("\nMNIST model saved:", MODEL_PATH)
print("MNIST results saved:", OUTPUT_PATH)
