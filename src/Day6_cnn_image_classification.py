import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "fashion-product-images-small"
IMAGES_DIR = DATA_DIR / "images"
STYLES_PATH = DATA_DIR / "styles.csv"

MODELS_DIR = ROOT_DIR / "models"
OUTPUT_DIR = ROOT_DIR / "output"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODELS_DIR / "day6_fashion_cnn.keras"
CONFUSION_MATRIX_PATH = OUTPUT_DIR / "day6_cnn_confusion_matrix.png"


def build_cnn(input_shape, num_classes, augmentation=None):
    """Build a lightweight Conv -> Pool -> Dropout -> Dense CNN."""
    model = keras.Sequential([layers.Input(shape=input_shape)])
    if augmentation is not None:
        model.add(augmentation)

    for filters in (16, 32, 32):
        model.add(layers.Conv2D(filters, (3, 3), activation="relu", padding="same"))
        model.add(layers.MaxPooling2D((2, 2)))
        model.add(layers.Dropout(0.25))

    model.add(layers.Flatten())
    model.add(layers.Dense(64, activation="relu"))
    model.add(layers.Dropout(0.4))
    model.add(layers.Dense(num_classes, activation="softmax"))

    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def run_fashion_mnist_prototype():
    """Quickly validate the CNN design on a lightweight Fashion-MNIST subset."""
    (x_train, y_train), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()

    x_train = np.expand_dims(x_train[:5000].astype("float32") / 255.0, axis=-1)
    y_train = y_train[:5000]
    x_test = np.expand_dims(x_test[:1000].astype("float32") / 255.0, axis=-1)
    y_test = y_test[:1000]

    model = build_cnn(input_shape=(28, 28, 1), num_classes=10)
    model.fit(x_train, y_train, epochs=3, batch_size=64, validation_split=0.1)

    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Fashion-MNIST Prototype -> Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")


def load_fashion_product_data(img_size=(96, 96), batch_size=32, max_samples=2000):
    """Load a lightweight subset of product images and labels from styles.csv."""
    image_paths, labels = [], []
    with open(STYLES_PATH, mode="r", encoding="utf-8", errors="ignore") as file:
        for row in csv.DictReader(file):
            product_id, category = row.get("id"), row.get("masterCategory")
            if not product_id or not category:
                continue
            img_path = IMAGES_DIR / f"{product_id}.jpg"
            if img_path.exists():
                image_paths.append(str(img_path))
                labels.append(category)
                if len(image_paths) >= max_samples:
                    break

    class_names = sorted(set(labels))
    label_to_id = {name: idx for idx, name in enumerate(class_names)}
    label_ids = np.array([label_to_id[name] for name in labels], dtype=np.int32)
    image_paths = np.array(image_paths)

    rng = np.random.default_rng(seed=42)
    indices = rng.permutation(len(image_paths))
    image_paths, label_ids = image_paths[indices], label_ids[indices]

    split_idx = int(0.8 * len(image_paths))

    def preprocess_image(path, label):
        img = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
        img = tf.image.resize(img, img_size) / 255.0
        return img, label

    def make_dataset(paths, targets):
        return (
            tf.data.Dataset.from_tensor_slices((paths, targets))
            .map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

    train_ds = make_dataset(image_paths[:split_idx], label_ids[:split_idx])
    val_ds = make_dataset(image_paths[split_idx:], label_ids[split_idx:])
    return train_ds, val_ds, class_names


def main():
    print("Step 1: Prototyping CNN on Fashion-MNIST...")
    run_fashion_mnist_prototype()

    print("\nStep 2: Loading Fashion Product Images dataset...")
    train_ds, val_ds, class_names = load_fashion_product_data()
    print("Categories:", class_names)

    data_augmentation = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
    ])

    print("\nStep 3: Training lightweight CNN on Fashion Product Images...")
    model = build_cnn(input_shape=(96, 96, 3), num_classes=len(class_names), augmentation=data_augmentation)
    model.fit(train_ds, validation_data=val_ds, epochs=5)

    val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
    print(f"Validation Loss: {val_loss:.4f}, Validation Accuracy: {val_accuracy:.4f}")

    print("\nStep 4: Generating Confusion Matrix...")
    y_true = np.concatenate([y.numpy() for _, y in val_ds], axis=0)
    y_pred = np.argmax(model.predict(val_ds, verbose=0), axis=1)
    cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=len(class_names)).numpy()
    print("Confusion Matrix:\n", cm)

    plt.figure(figsize=(8, 6))
    plt.imshow(cm, cmap="Blues")
    plt.title("Day 6 CNN Confusion Matrix")
    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")
    plt.xticks(range(len(class_names)), class_names, rotation=45, ha="right")
    plt.yticks(range(len(class_names)), class_names)
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()
    print("Confusion matrix saved:", CONFUSION_MATRIX_PATH)

    print("\nStep 5: Saving catalog classifier...")
    model.save(MODEL_PATH)
    print("Catalog CNN model saved:", MODEL_PATH)


if __name__ == "__main__":
    main()
