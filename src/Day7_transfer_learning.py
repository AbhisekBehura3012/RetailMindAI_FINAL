import csv
from pathlib import Path
import sys
from tensorflow import keras
from tensorflow.keras import layers

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.Day6_cnn_image_classification import build_cnn, load_fashion_product_data

MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DAY6_MODEL_PATH = MODELS_DIR / "day6_fashion_cnn.keras"
DAY7_MODEL_PATH = MODELS_DIR / "day7_mobilenetv2_transfer.keras"
COMPARISON_PATH = OUTPUT_DIR / "day7_transfer_learning_comparison.csv"


def build_transfer_model(input_shape, num_classes):
    """Load frozen MobileNetV2 base and attach a small classification head."""
    base_model = keras.applications.MobileNetV2(
        input_shape=input_shape, alpha=0.35, include_top=False, weights="imagenet"
    )
    base_model.trainable = False

    inputs = keras.Input(shape=input_shape)
    # MobileNetV2 expects [-1, 1] inputs, while dataset images are in [0, 1].
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def main():
    img_size = (96, 96)
    print("Loading Fashion Product Images dataset...")
    train_ds, val_ds, class_names = load_fashion_product_data(img_size=img_size, max_samples=2000)
    print("Categories:", class_names)

    print("\nTraining MobileNetV2 transfer learning head...")
    transfer_model = build_transfer_model(input_shape=(*img_size, 3), num_classes=len(class_names))
    transfer_model.fit(train_ds, validation_data=val_ds, epochs=5)

    tl_loss, tl_acc = transfer_model.evaluate(val_ds, verbose=0)
    print(f"Day 7 MobileNetV2 -> Loss: {tl_loss:.4f}, Accuracy: {tl_acc:.4f}")

    print("\nComparing against Day 6 from-scratch CNN on the same split...")
    if DAY6_MODEL_PATH.exists():
        day6_model = keras.models.load_model(DAY6_MODEL_PATH)
    else:
        day6_model = build_cnn(input_shape=(*img_size, 3), num_classes=len(class_names))
        day6_model.fit(train_ds, validation_data=val_ds, epochs=5, verbose=0)

    cnn_loss, cnn_acc = day6_model.evaluate(val_ds, verbose=0)
    print(f"Day 6 From-Scratch CNN -> Loss: {cnn_loss:.4f}, Accuracy: {cnn_acc:.4f}")

    with open(COMPARISON_PATH, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Model", "Validation Loss", "Validation Accuracy"])
        writer.writerow(["Day 6 From-Scratch CNN", f"{cnn_loss:.4f}", f"{cnn_acc:.4f}"])
        writer.writerow(["Day 7 MobileNetV2 Transfer Learning", f"{tl_loss:.4f}", f"{tl_acc:.4f}"])
    print("Comparison saved:", COMPARISON_PATH)

    transfer_model.save(DAY7_MODEL_PATH)
    print("Upgraded vision model saved:", DAY7_MODEL_PATH)


if __name__ == "__main__":
    main()
