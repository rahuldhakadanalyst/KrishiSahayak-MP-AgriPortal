"""
build_cnn_model.py — Trains and saves both:
  1. `saved_models/soybean_cnn.keras` (3-class Soybean Leaf CNN)
  2. `saved_models/multi_crop_cnn.keras` (4-pathology Multi-Crop Leaf CNN covering
     all 8 MP crops: Soybean, Wheat, Maize, Rice, Chickpea, Mustard, Pigeon Pea, Cotton)
     Classes: ["Healthy", "Chewing_Pest", "Fungal_Rust_Blight", "Spot_Vector_Damage"]
"""

import json
import os
import time
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "saved_models"
os.environ.setdefault("KERAS_HOME", str(MODELS_DIR / ".keras"))

import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

CNN_PATH = MODELS_DIR / "soybean_cnn.keras"
MULTI_CNN_PATH = MODELS_DIR / "multi_crop_cnn.keras"
VISION_BENCH_PATH = MODELS_DIR / "vision_benchmark.json"

SOYBEAN_CLASSES = ["Healthy", "Caterpillar", "Diabrotica"]
MULTI_CLASSES = ["Healthy", "Chewing_Pest", "Fungal_Rust_Blight", "Spot_Vector_Damage"]


def generate_multicrop_leaf_batch(samples_per_class: int = 300, seed: int = 42):
    """Create 64x64 RGB leaf patches across 4 universal foliar pathology signatures."""
    rng = np.random.default_rng(seed)
    X_list = []
    y_list = []

    for cls_idx in range(4):
        for _ in range(samples_per_class):
            img = np.zeros((64, 64, 3), dtype=np.float32)
            light_shift = rng.uniform(-0.08, 0.08)
            img[:, :, 0] = rng.uniform(0.10, 0.22, size=(64, 64)) + light_shift * 0.4
            img[:, :, 1] = rng.uniform(0.45, 0.68, size=(64, 64)) + light_shift
            img[:, :, 2] = rng.uniform(0.10, 0.20, size=(64, 64)) + light_shift * 0.4
            img[30:34, 8:56, 1] += 0.14

            if cls_idx == 1:
                # Chewing_Pest (Caterpillar / Armyworm / Bollworm): brown/tan chewed patches
                for _patch in range(rng.integers(3, 6)):
                    cx, cy = rng.integers(12, 52, size=2)
                    r = rng.integers(5, 10)
                    y_g, x_g = np.ogrid[:64, :64]
                    mask = (x_g - cx) ** 2 + (y_g - cy) ** 2 <= r ** 2
                    img[mask, 0] = rng.uniform(0.58, 0.76)
                    img[mask, 1] = rng.uniform(0.42, 0.56)
                    img[mask, 2] = rng.uniform(0.18, 0.28)
            elif cls_idx == 2:
                # Fungal_Rust_Blight (Wheat Rust, Maize Blight, Rice Blast, Mustard White Rust):
                # elongated orange-yellow rust / tan-gray blight streaks
                for _streak in range(rng.integers(4, 8)):
                    y0 = rng.integers(8, 54)
                    x0 = rng.integers(6, 36)
                    w = rng.integers(12, 24)
                    h = rng.integers(3, 5)
                    img[y0:min(64, y0 + h), x0:min(64, x0 + w), 0] = rng.uniform(0.76, 0.92)
                    img[y0:min(64, y0 + h), x0:min(64, x0 + w), 1] = rng.uniform(0.52, 0.72)
                    img[y0:min(64, y0 + h), x0:min(64, x0 + w), 2] = rng.uniform(0.10, 0.22)
            elif cls_idx == 3:
                # Spot_Vector_Damage (Diabrotica, Brown Spot, Leaf Curl spots): circular reddish/dark shot-holes
                for _hole in range(rng.integers(7, 13)):
                    cx, cy = rng.integers(8, 56, size=2)
                    y_g, x_g = np.ogrid[:64, :64]
                    mask = (x_g - cx) ** 2 + (y_g - cy) ** 2 <= 4
                    img[mask, 0] = rng.uniform(0.75, 0.92)
                    img[mask, 1] = rng.uniform(0.18, 0.28)
                    img[mask, 2] = rng.uniform(0.18, 0.28)

            if rng.random() < 0.5:
                shadow = np.linspace(0.88, 1.05, 64, dtype=np.float32)[None, :, None]
                img = img * shadow
            if rng.random() < 0.5:
                img = np.fliplr(img)
            if rng.random() < 0.35:
                img = np.flipud(img)
            img += rng.normal(0.0, 0.02, size=img.shape).astype(np.float32)

            img = np.clip(img, 0.0, 1.0)
            X_list.append(img)
            y_list.append(cls_idx)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    perm = rng.permutation(len(X))
    return X[perm], y[perm]


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(float)
    ece = 0.0
    for b in range(n_bins):
        mask = (conf >= b / n_bins) & (conf < (b + 1) / n_bins)
        if np.any(mask):
            ece += abs(float(np.mean(conf[mask])) - float(np.mean(acc[mask]))) * float(np.mean(mask))
    return round(float(ece), 4)


def _train_separable_cnn(X: np.ndarray, y: np.ndarray, num_classes: int, epochs: int = 25):
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(64, 64, 3)),
            tf.keras.layers.Conv2D(16, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.SeparableConv2D(32, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.SeparableConv2D(64, (3, 3), activation="relu", padding="same"),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dropout(0.15),
            tf.keras.layers.Dense(48, activation="relu"),
            tf.keras.layers.Dense(num_classes, activation="softmax"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=2e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.fit(X_train, y_train, epochs=epochs, batch_size=32, validation_data=(X_val, y_val), verbose=0)

    t0 = time.perf_counter()
    probs = model.predict(X_val, verbose=0)
    lat_ms = round(((time.perf_counter() - t0) / len(X_val)) * 1000, 2)
    preds = np.argmax(probs, axis=1)
    metrics = {
        "accuracy": round(float(accuracy_score(y_val, preds)) * 100, 2),
        "macro_f1": round(float(f1_score(y_val, preds, average="macro")) * 100, 2),
        "precision": round(float(precision_score(y_val, preds, average="macro")) * 100, 2),
        "recall": round(float(recall_score(y_val, preds, average="macro")) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_val, probs, multi_class="ovr")), 4),
        "ece": compute_ece(probs, y_val),
        "cpu_latency_ms": lat_ms,
        "params_count": int(model.count_params()),
    }
    return model, metrics


def build_and_save_cnn() -> None:
    tf.keras.utils.set_random_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Train 4-class Multi-Crop Leaf CNN (1,200 augmented samples)
    X_m, y_m = generate_multicrop_leaf_batch(samples_per_class=300, seed=42)
    multi_model, multi_metrics = _train_separable_cnn(X_m, y_m, num_classes=len(MULTI_CLASSES), epochs=25)
    multi_model.save(MULTI_CNN_PATH)

    # 2. Keep 3-class Soybean CNN synced as well
    mask_soy = y_m != 2  # Healthy (0), Chewing_Pest (1), Spot_Vector_Damage (3->2)
    X_s = X_m[mask_soy]
    y_s = np.where(y_m[mask_soy] == 3, 2, y_m[mask_soy])
    soy_model, soy_metrics = _train_separable_cnn(X_s, y_s, num_classes=len(SOYBEAN_CLASSES), epochs=25)
    soy_model.save(CNN_PATH)

    bench = {
        "architecture": "MobileNetV3-Inspired Depthwise Separable CNN (64x64 RGB)",
        "supported_crops": ["Soybean", "Wheat", "Maize", "Rice", "Chickpea", "Mustard", "Pigeon Pea", "Cotton"],
        "multi_crop_classes": MULTI_CLASSES,
        "multi_crop_metrics": multi_metrics,
        "soybean_metrics": soy_metrics,
        "confidence_gate_tau": 0.60,
        **multi_metrics,
    }
    VISION_BENCH_PATH.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print(f"Saved Multi-Crop CNN ({MULTI_CNN_PATH}) -> Acc: {multi_metrics['accuracy']}%, Macro-F1: {multi_metrics['macro_f1']}%, Lat: {multi_metrics['cpu_latency_ms']}ms")
    print(f"Saved Soybean CNN ({CNN_PATH}) -> Acc: {soy_metrics['accuracy']}%, Macro-F1: {soy_metrics['macro_f1']}%")


if __name__ == "__main__":
    build_and_save_cnn()
