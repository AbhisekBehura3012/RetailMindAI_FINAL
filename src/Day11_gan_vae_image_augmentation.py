"""
Day 11 – GANs & VAEs – Image Augmentation
Generate synthetic images for a rare product category using a VAE and measure CNN accuracy lift.
"""

from pathlib import Path
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from PIL import Image
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import Model, backend as K, layers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import (
    Conv2D, Conv2DTranspose, Dense, Dropout, Flatten,
    GlobalAveragePooling2D, Input, Lambda, MaxPooling2D, Reshape,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "fashion-product-images-small"
IMAGES_DIR = DATA_DIR / "images"
STYLES_CSV = DATA_DIR / "styles.csv"
OUTPUT_DIR = ROOT / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SYNTH_PLOT = OUTPUT_DIR / "day11_synthetic_samples.png"
COMPARE_CSV = OUTPUT_DIR / "day11_accuracy_comparison.csv"

IMG_SIZE = 32
LATENT_DIM = 16

np.random.seed(42)
tf.random.set_seed(42)

print("Step 1: Loading dataset and finding rare category ...")
df = pd.read_csv(STYLES_CSV, on_bad_lines="skip")
df["image_path"] = df["id"].astype(str) + ".jpg"
df = df[["id", "articleType", "image_path"]].dropna()

existing = set(os.listdir(IMAGES_DIR))
df = df[df["image_path"].isin(existing)]
counts = df["articleType"].value_counts()
print(f"  Total classes: {len(counts)}")


def load_image(path):
    """Load image from disk, resize, and return as float32 array in [0, 1]."""
    try:
        img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE))
        return np.array(img, dtype="float32") / 255.0
    except Exception:
        return None


def load_class_images(frame):
    imgs = [load_image(IMAGES_DIR / p) for p in frame["image_path"]]
    return np.array([img for img in imgs if img is not None])


# Pick the rarest class that has at least 5 valid images for VAE training.
rare_class, rare_images = None, np.array([])
for cls in counts.index[::-1]:
    imgs = load_class_images(df[df["articleType"] == cls])
    if len(imgs) >= 5:
        rare_class, rare_images = cls, imgs
        break

print(f"  Chosen rare class: '{rare_class}' ({len(rare_images)} images)")

print("\nStep 2: Building VAE ...")


def sampling(args):
    """Draw a sample from the latent Gaussian: z = mean + eps * std."""
    z_mean, z_log_var = args
    eps = K.random_normal(shape=K.shape(z_mean))
    return z_mean + K.exp(0.5 * z_log_var) * eps


enc_input = Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="vae_input")
x = Conv2D(16, 3, strides=2, padding="same", activation="relu")(enc_input)
x = Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)
x = Flatten()(x)
z_mean = Dense(LATENT_DIM, name="z_mean")(x)
z_log_var = Dense(LATENT_DIM, name="z_log_var")(x)
z = Lambda(sampling, name="z")([z_mean, z_log_var])
encoder = Model(enc_input, [z_mean, z_log_var, z], name="encoder")

dec_input = Input(shape=(LATENT_DIM,), name="dec_input")
x = Dense(8 * 8 * 32, activation="relu")(dec_input)
x = Reshape((8, 8, 32))(x)
x = Conv2DTranspose(32, 3, strides=2, padding="same", activation="relu")(x)
x = Conv2DTranspose(16, 3, strides=2, padding="same", activation="relu")(x)
dec_output = Conv2DTranspose(3, 3, padding="same", activation="sigmoid")(x)
decoder = Model(dec_input, dec_output, name="decoder")


class VAELossLayer(layers.Layer):
    def call(self, inputs):
        original, reconstructed, z_m, z_lv = inputs
        recon_loss = tf.reduce_sum(tf.keras.losses.binary_crossentropy(original, reconstructed), axis=(1, 2))
        kl_loss = -0.5 * tf.reduce_sum(1 + z_lv - tf.square(z_m) - tf.exp(z_lv), axis=1)
        self.add_loss(tf.reduce_mean(recon_loss + kl_loss))
        return reconstructed


vae_input = Input(shape=(IMG_SIZE, IMG_SIZE, 3))
z_mean_, z_log_var_, z_ = encoder(vae_input)
reconstructed = decoder(z_)
vae_output = VAELossLayer(name="vae_loss")([vae_input, reconstructed, z_mean_, z_log_var_])
vae = Model(vae_input, vae_output, name="day11_vae")
vae.compile(optimizer=tf.keras.optimizers.Adam())
vae.summary()

if len(rare_images) < 20:
    repeat_times = max(1, 20 // len(rare_images))
    train_data = np.tile(rare_images, (repeat_times, 1, 1, 1))
else:
    train_data = rare_images

vae.fit(train_data, None, epochs=30, batch_size=max(2, min(8, len(train_data))), verbose=1)

print("\nStep 3: Generating synthetic images ...")
NUM_SYNTHETIC = 16
random_latent = np.random.normal(size=(NUM_SYNTHETIC, LATENT_DIM))
synthetic_imgs = decoder.predict(random_latent)

fig, axes = plt.subplots(4, 4, figsize=(8, 8))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(np.clip(synthetic_imgs[i], 0, 1))
    ax.axis("off")
    ax.set_title(f"Synth {i + 1}", fontsize=7)
fig.suptitle(f"Day 11 – VAE Synthetic Samples for '{rare_class}'", fontsize=11)
plt.tight_layout()
plt.savefig(SYNTH_PLOT, dpi=100)
plt.close()
print(f"  Synthetic samples saved -> {SYNTH_PLOT}")

print("\nStep 4: Measuring per-class accuracy lift with synthetic images ...")
top_classes = list(counts.head(5).index) + [rare_class]
sub_df = df[df["articleType"].isin(top_classes)]

le = LabelEncoder().fit(top_classes)
label_map = {cls: idx for idx, cls in enumerate(le.classes_)}
all_imgs, all_labels = [], []
for _, row in sub_df.iterrows():
    img = load_image(IMAGES_DIR / row["image_path"])
    if img is not None:
        all_imgs.append(img)
        all_labels.append(label_map[row["articleType"]])

all_imgs = np.array(all_imgs)
all_labels = np.array(all_labels)
print(f"  Loaded {len(all_imgs)} images across {len(top_classes)} classes")

idx = np.arange(len(all_imgs))
np.random.shuffle(idx)
split = int(0.8 * len(idx))
X_train_base, X_val = all_imgs[idx[:split]], all_imgs[idx[split:]]
y_train_base, y_val = all_labels[idx[:split]], all_labels[idx[split:]]


def build_cnn(num_classes):
    """Simple 2-block CNN for multi-class product image classification."""
    model = tf.keras.Sequential([
        Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        Conv2D(16, 3, padding="same", activation="relu"),
        MaxPooling2D(2),
        Conv2D(32, 3, padding="same", activation="relu"),
        MaxPooling2D(2),
        GlobalAveragePooling2D(),
        Dropout(0.3),
        Dense(num_classes, activation="softmax"),
    ], name="day11_product_cnn")
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def per_class_accuracy(model, X_val, y_val, le):
    """Compute accuracy per class."""
    preds = np.argmax(model.predict(X_val, verbose=0), axis=1)
    results = {}
    for cls_idx, cls_name in enumerate(le.classes_):
        mask = y_val == cls_idx
        results[cls_name] = (preds[mask] == cls_idx).mean() if mask.sum() > 0 else None
    return results


es = EarlyStopping(patience=5, restore_best_weights=True, verbose=0)
num_classes = len(top_classes)

cnn_base = build_cnn(num_classes)
cnn_base.fit(X_train_base, y_train_base, epochs=20, batch_size=16, validation_data=(X_val, y_val), callbacks=[es], verbose=0)
base_acc = per_class_accuracy(cnn_base, X_val, y_val, le)

rare_label_idx = le.transform([rare_class])[0]
X_train_aug = np.concatenate([X_train_base, synthetic_imgs[:NUM_SYNTHETIC]])
y_train_aug = np.concatenate([y_train_base, np.full(NUM_SYNTHETIC, rare_label_idx, dtype=int)])

cnn_aug = build_cnn(num_classes)
cnn_aug.fit(X_train_aug, y_train_aug, epochs=20, batch_size=16, validation_data=(X_val, y_val), callbacks=[es], verbose=0)
aug_acc = per_class_accuracy(cnn_aug, X_val, y_val, le)

rows = []
for cls in le.classes_:
    b, a = base_acc.get(cls), aug_acc.get(cls)
    rows.append({
        "Class": cls,
        "Baseline Accuracy": round(b * 100, 2) if b is not None else "N/A (0 samples)",
        "Augmented Accuracy": round(a * 100, 2) if a is not None else "N/A (0 samples)",
        "Is Rare Class": cls == rare_class,
    })

compare_df = pd.DataFrame(rows)
compare_df.to_csv(COMPARE_CSV, index=False)
print(compare_df.to_string(index=False))
print(f"\n=== Day 11 Complete ===\n  CSV: {COMPARE_CSV}\n  Plot: {SYNTH_PLOT}")
