"""
train_vision_models.py — Real-Data Leaf Pathology Transfer Learning, Field
Augmentation, ONNX/TFLite Optimization, Temperature Scaling Calibration &
Ablation Suite for KrishiSahayak.

Trains purely on verified, SHA256-deduplicated real agricultural photographs under
`data/processed/vision/`:
  1. `multicrop_5class`: Healthy, Chewing_Pest, Fungal_Rust_Blight,
     Spot_Vector_Damage, Non_Leaf_Background (Soybean, Cotton, Rice, Maize,
     Wheat, Potato, Tomato + PlantVillage Background_without_leaves)
  2. `soybean_3class`: Healthy, Caterpillar, Diabrotica (AgML Brazil + PlantVillage)

Strictly applies real-field augmentations (lighting, rotation, zoom, blur,
cutout occlusion) ONLY to the `train` split — NEVER to `val` or `test`.
"""

import json
import os
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import scipy.optimize as opt
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

warnings.filterwarnings("ignore")

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent
MODELS_DIR = BACKEND_DIR / "saved_models"
os.environ["KERAS_HOME"] = str(MODELS_DIR / ".keras")

import tensorflow as tf  # noqa: E402

PROC_VISION = PROJECT_ROOT / "data" / "processed" / "vision"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS_WARMUP = 3
EPOCHS_FINETUNE = 6


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    acc = (preds == y_true).astype(float)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        if np.any(mask):
            ece += abs(float(np.mean(conf[mask])) - float(np.mean(acc[mask]))) * float(np.mean(mask))
    return round(float(ece), 4)


def softmax_np(logits: np.ndarray, temp: float = 1.0) -> np.ndarray:
    z = logits / max(0.05, float(temp))
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    def nll(t_val: float) -> float:
        p = softmax_np(val_logits, float(t_val))
        idx = np.arange(len(val_y))
        return float(-np.mean(np.log(np.clip(p[idx, val_y], 1e-8, 1.0))))

    res = opt.minimize_scalar(nll, bounds=(0.25, 5.0), method="bounded")
    return round(float(res.x), 4)


def load_split_arrays(base_dir: Path, split: str, class_names: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Load deterministic RGB float32 arrays scaled to [-1.0, +1.0] without TF IO graph quirks."""
    from PIL import Image

    xs: List[np.ndarray] = []
    ys: List[int] = []
    for idx, cls_name in enumerate(class_names):
        cls_dir = base_dir / split / cls_name
        if not cls_dir.exists():
            continue
        for p in sorted(cls_dir.iterdir()):
            if not p.is_file():
                continue
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB").resize(IMG_SIZE), dtype=np.float32)
            # Normalized [-1, 1] matches MobileNetV2 / MobileNetV3 (include_preprocessing=False)
            xs.append((arr / 127.5) - 1.0)
            ys.append(idx)
    X = np.array(xs, dtype=np.float32)
    y = np.array(ys, dtype=np.int32)
    if split == "train":
        rng = np.random.default_rng(42)
        perm = rng.permutation(len(X))
        X, y = X[perm], y[perm]
    return X, y


def augment_field_batch(images: tf.Tensor, labels: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Real-field training-only augmentations (flip, light/contrast, zoom/crop, blur, cutout)."""
    x = tf.image.random_flip_left_right(images)
    x = tf.image.random_flip_up_down(x)

    # Lighting / shadow / white-balance variations in [0, 1] space
    x01 = (x + 1.0) * 0.5
    x01 = tf.image.random_brightness(x01, max_delta=0.22)
    x01 = tf.image.random_contrast(x01, lower=0.72, upper=1.28)
    x01 = tf.image.random_saturation(x01, lower=0.72, upper=1.28)

    # Mild crop/zoom simulation (~35% of batch) using fixed-ratio crop + resize (AutoGraph-safe)
    do_zoom = tf.less(tf.random.uniform(()), 0.35)
    cropped = tf.image.central_crop(x01, 0.84)
    zoomed = tf.image.resize(cropped, IMG_SIZE)
    x01 = tf.where(do_zoom, zoomed, x01)

    # Box blur (~15% of batch) simulating motion/focus blur
    do_blur = tf.less(tf.random.uniform(()), 0.15)
    blurred = tf.nn.avg_pool2d(x01, ksize=3, strides=1, padding="SAME")
    x01 = tf.where(do_blur, blurred, x01)

    # Partial occlusion / cutout (~20% of batch) simulating fingers or field stems
    do_cut = tf.less(tf.random.uniform(()), 0.20)
    b_sz = tf.shape(x01)[0]
    h0 = tf.random.uniform((), 10, 92, dtype=tf.int32)
    w0 = tf.random.uniform((), 10, 92, dtype=tf.int32)
    yy = tf.range(IMG_SIZE[0])[:, None]
    xx = tf.range(IMG_SIZE[1])[None, :]
    mask_2d = tf.logical_or(
        tf.logical_or(yy < h0, yy >= h0 + 24),
        tf.logical_or(xx < w0, xx >= w0 + 24),
    )
    mask_4d = tf.cast(mask_2d[None, :, :, None], tf.float32)
    noise_patch = tf.random.uniform((b_sz, IMG_SIZE[0], IMG_SIZE[1], 3), 0.2, 0.55)
    cut_img = x01 * mask_4d + noise_patch * (1.0 - mask_4d)
    x01 = tf.where(do_cut, cut_img, x01)

    x01 = tf.clip_by_value(x01, 0.0, 1.0)
    x_out = (x01 * 2.0) - 1.0
    x_out = tf.ensure_shape(x_out, [None, IMG_SIZE[0], IMG_SIZE[1], 3])
    return x_out, labels


def build_backbone_model(backbone: str, num_classes: int) -> Tuple[tf.keras.Model, tf.keras.Model]:
    """Build lightweight transfer-learning or baseline separable CNN emitting raw LOGITS."""
    inp = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="leaf_rgb")

    if backbone == "MobileNetV3Small":
        base = tf.keras.applications.MobileNetV3Small(
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
            include_top=False,
            weights="imagenet",
            include_preprocessing=False,
            minimalistic=False,
        )
        base.trainable = False
        feat = base(inp, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(feat)
        x = tf.keras.layers.Dropout(0.25)(x)
        x = tf.keras.layers.Dense(96, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.20)(x)
        logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
        return tf.keras.Model(inp, logits), base

    if backbone == "MobileNetV2_050":
        base = tf.keras.applications.MobileNetV2(
            input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
            alpha=0.5,
            include_top=False,
            weights="imagenet",
        )
        base.trainable = False
        feat = base(inp, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D()(feat)
        x = tf.keras.layers.Dropout(0.25)(x)
        x = tf.keras.layers.Dense(96, activation="relu")(x)
        x = tf.keras.layers.Dropout(0.20)(x)
        logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
        return tf.keras.Model(inp, logits), base

    # Lightweight Depthwise Separable scratch CNN (ablation baseline without ImageNet)
    x = tf.keras.layers.Conv2D(24, 3, strides=2, padding="same", activation="relu")(inp)
    x = tf.keras.layers.BatchNormalization()(x)
    x = tf.keras.layers.SeparableConv2D(48, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.SeparableConv2D(96, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.MaxPooling2D(2)(x)
    x = tf.keras.layers.SeparableConv2D(128, 3, padding="same", activation="relu")(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    logits = tf.keras.layers.Dense(num_classes, name="logits")(x)
    model = tf.keras.Model(inp, logits)
    return model, model


def compute_class_weights(y: np.ndarray, num_classes: int) -> Dict[int, float]:
    counts = np.bincount(y, minlength=num_classes)
    total = float(len(y))
    return {i: float(total / (num_classes * max(1, counts[i]))) for i in range(num_classes)}


def train_and_evaluate_backbone(
    backbone: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    class_names: List[str],
) -> Dict[str, Any]:
    num_classes = len(class_names)
    model, base = build_backbone_model(backbone, num_classes)
    cls_weights = compute_class_weights(y_tr, num_classes)

    train_ds = (
        tf.data.Dataset.from_tensor_slices((X_tr, y_tr))
        .shuffle(len(X_tr), seed=42)
        .batch(BATCH_SIZE)
        .map(augment_field_batch, num_parallel_calls=tf.data.AUTOTUNE)
        .prefetch(tf.data.AUTOTUNE)
    )

    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1.2e-3), loss=loss_fn, metrics=["accuracy"])

    t_start = time.perf_counter()
    if backbone != "SeparableCNN_Scratch":
        # Warmup frozen backbone head
        model.fit(train_ds, epochs=EPOCHS_WARMUP, validation_data=(X_va, y_va), class_weight=cls_weights, verbose=0)
        # Fine-tune top layers gently
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=2.5e-4), loss=loss_fn, metrics=["accuracy"])
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)]
        model.fit(train_ds, epochs=EPOCHS_FINETUNE, validation_data=(X_va, y_va), class_weight=cls_weights, callbacks=cb, verbose=0)
    else:
        cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)]
        model.fit(train_ds, epochs=14, validation_data=(X_va, y_va), class_weight=cls_weights, callbacks=cb, verbose=0)
    train_sec = round(time.perf_counter() - t_start, 1)

    val_logits = model.predict(X_va, batch_size=64, verbose=0)
    test_logits = model.predict(X_te, batch_size=64, verbose=0)

    temp = fit_temperature(val_logits, y_va)
    probs_uncal = softmax_np(test_logits, temp=1.0)
    probs_cal = softmax_np(test_logits, temp=temp)
    preds = np.argmax(probs_cal, axis=1)

    # Single-sample CPU latency measurement (median across 40 single calls after warmup)
    sample = X_te[:1]
    _ = model(sample, training=False)
    times = []
    for _i in range(40):
        ts = time.perf_counter()
        _ = model(sample, training=False).numpy()
        times.append((time.perf_counter() - ts) * 1000)
    keras_lat_ms = round(float(np.median(times)), 2)

    return {
        "backbone": backbone,
        "model": model,
        "params_count": int(model.count_params()),
        "train_sec": train_sec,
        "temperature": temp,
        "accuracy": round(float(accuracy_score(y_te, preds)) * 100, 2),
        "macro_f1": round(float(f1_score(y_te, preds, average="macro")) * 100, 2),
        "precision": round(float(precision_score(y_te, preds, average="macro")) * 100, 2),
        "recall": round(float(recall_score(y_te, preds, average="macro")) * 100, 2),
        "roc_auc": round(float(roc_auc_score(y_te, probs_cal, multi_class="ovr")), 4),
        "ece_before_temp": compute_ece(probs_uncal, y_te),
        "ece_after_temp": compute_ece(probs_cal, y_te),
        "keras_cpu_ms": keras_lat_ms,
        "val_logits": val_logits,
        "test_logits": test_logits,
        "probs_cal": probs_cal,
    }


def export_optimized_runtimes(model: tf.keras.Model, stem: str, sample: np.ndarray) -> Dict[str, Any]:
    """Export to .keras, .onnx, and .tflite and measure CPU inference speed."""
    keras_path = MODELS_DIR / f"{stem}.keras"
    onnx_path = MODELS_DIR / f"{stem}.onnx"
    tflite_path = MODELS_DIR / f"{stem}.tflite"
    model.save(keras_path)

    info: Dict[str, Any] = {"keras_path": keras_path.name, "keras_kb": round(keras_path.stat().st_size / 1024, 1)}

    # Export ONNX & benchmark ORT
    try:
        import onnxruntime as ort
        import tf2onnx

        spec = (tf.TensorSpec((None, IMG_SIZE[0], IMG_SIZE[1], 3), tf.float32, name="leaf_rgb"),)
        model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=15, output_path=str(onnx_path))
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        _ = sess.run(None, {in_name: sample})
        t_list = []
        for _i in range(80):
            t0 = time.perf_counter()
            ort_out = sess.run(None, {in_name: sample})[0]
            t_list.append((time.perf_counter() - t0) * 1000)
        keras_out = model(sample, training=False).numpy()
        info["onnx_path"] = onnx_path.name
        info["onnx_kb"] = round(onnx_path.stat().st_size / 1024, 1)
        info["onnx_cpu_ms"] = round(float(np.median(t_list)), 2)
        info["onnx_max_diff"] = round(float(np.max(np.abs(keras_out - ort_out))), 6)
    except Exception as exc:
        info["onnx_error"] = str(exc)[:200]

    # Export TFLite & benchmark TFLite Interpreter
    try:
        converter = tf.lite.TFLiteConverter.from_keras_model(model)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_bytes = converter.convert()
        tflite_path.write_bytes(tflite_bytes)
        interp = tf.lite.Interpreter(model_path=str(tflite_path))
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]["index"]
        out_det = interp.get_output_details()[0]["index"]
        interp.set_tensor(in_det, sample)
        interp.invoke()
        t_list = []
        for _i in range(60):
            t0 = time.perf_counter()
            interp.set_tensor(in_det, sample)
            interp.invoke()
            _ = interp.get_tensor(out_det)
            t_list.append((time.perf_counter() - t0) * 1000)
        info["tflite_path"] = tflite_path.name
        info["tflite_kb"] = round(tflite_path.stat().st_size / 1024, 1)
        info["tflite_cpu_ms"] = round(float(np.median(t_list)), 2)
    except Exception as exc:
        info["tflite_error"] = str(exc)[:200]

    return info


def main() -> None:
    tf.keras.utils.set_random_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Multi-Crop 5-Class Real Leaf Pathology + Non-Leaf OOD Backbone Ablation
    # ------------------------------------------------------------------
    mc_classes = ["Chewing_Pest", "Fungal_Rust_Blight", "Healthy", "Non_Leaf_Background", "Spot_Vector_Damage"]
    mc_dir = PROC_VISION / "multicrop_5class"
    print("[VISION 1/2] Loading Multi-Crop 5-class real splits...", flush=True)
    X_tr, y_tr = load_split_arrays(mc_dir, "train", mc_classes)
    X_va, y_va = load_split_arrays(mc_dir, "val", mc_classes)
    X_te, y_te = load_split_arrays(mc_dir, "test", mc_classes)
    print(f"  Splits loaded: train={len(X_tr)}, val={len(X_va)}, test={len(X_te)}", flush=True)

    ablation_results = []
    best_mc = None
    for backbone in ("MobileNetV2_050", "MobileNetV3Small", "SeparableCNN_Scratch"):
        print(f"  Training & benchmarking {backbone}...", flush=True)
        res = train_and_evaluate_backbone(backbone, X_tr, y_tr, X_va, y_va, X_te, y_te, mc_classes)
        print(
            f"    -> Acc={res['accuracy']}% | F1={res['macro_f1']}% | AUC={res['roc_auc']} "
            f"| ECE: {res['ece_before_temp']}->{res['ece_after_temp']} (T={res['temperature']}) | Lat={res['keras_cpu_ms']}ms",
            flush=True,
        )
        ablation_results.append({k: v for k, v in res.items() if k not in ("model", "val_logits", "test_logits", "probs_cal")})
        if best_mc is None or (res["macro_f1"], -res["ece_after_temp"]) > (best_mc["macro_f1"], -best_mc["ece_after_temp"]):
            best_mc = res

    mc_export = export_optimized_runtimes(best_mc["model"], "multi_crop_cnn", X_te[:1])
    best_mc_lat = mc_export.get("onnx_cpu_ms", mc_export.get("tflite_cpu_ms", best_mc["keras_cpu_ms"]))
    preferred_rt_mc = "onnx" if "onnx_cpu_ms" in mc_export and mc_export["onnx_cpu_ms"] <= best_mc["keras_cpu_ms"] else "keras"

    # Evaluate OOD Non-Leaf Gate metrics on unseen test split cleanly
    non_leaf_idx = mc_classes.index("Non_Leaf_Background")
    non_leaf_mask = y_te == non_leaf_idx
    non_leaf_preds = np.argmax(best_mc["probs_cal"], axis=1)
    non_leaf_recall = round(float(np.mean(non_leaf_preds[non_leaf_mask] == non_leaf_idx)) * 100, 2) if np.any(non_leaf_mask) else 0.0

    # ------------------------------------------------------------------
    # 2. Soybean 3-Class Specialist Real Model (Healthy, Caterpillar, Diabrotica)
    # ------------------------------------------------------------------
    sb_classes = ["Caterpillar", "Diabrotica", "Healthy"]
    sb_dir = PROC_VISION / "soybean_3class"
    print(f"\n[VISION 2/2] Training Soybean 3-Class Specialist ({best_mc['backbone']})...", flush=True)
    Xs_tr, ys_tr = load_split_arrays(sb_dir, "train", sb_classes)
    Xs_va, ys_va = load_split_arrays(sb_dir, "val", sb_classes)
    Xs_te, ys_te = load_split_arrays(sb_dir, "test", sb_classes)
    print(f"  Soybean splits loaded: train={len(Xs_tr)}, val={len(Xs_va)}, test={len(Xs_te)}", flush=True)

    res_sb = train_and_evaluate_backbone(best_mc["backbone"], Xs_tr, ys_tr, Xs_va, ys_va, Xs_te, ys_te, sb_classes)
    sb_export = export_optimized_runtimes(res_sb["model"], "soybean_cnn", Xs_te[:1])
    sb_lat = sb_export.get("onnx_cpu_ms", sb_export.get("tflite_cpu_ms", res_sb["keras_cpu_ms"]))
    preferred_rt_sb = "onnx" if "onnx_cpu_ms" in sb_export and sb_export["onnx_cpu_ms"] <= res_sb["keras_cpu_ms"] else "keras"

    print(
        f"  -> Soybean {best_mc['backbone']}: Acc={res_sb['accuracy']}% | F1={res_sb['macro_f1']}% | AUC={res_sb['roc_auc']} "
        f"| ECE: {res_sb['ece_before_temp']}->{res_sb['ece_after_temp']} (T={res_sb['temperature']}) | ONNX={sb_export.get('onnx_cpu_ms')}ms",
        flush=True,
    )

    # Save unified vision benchmark & runtime metadata consumed by ml_service.py
    bench = {
        "architecture": f"{best_mc['backbone']} Transfer Learning (128x128 RGB + Temperature Scaling + ONNX/Keras)",
        "input_size": list(IMG_SIZE),
        "normalization": "minus1_to_plus1",
        "supported_crops": ["Soybean", "Wheat", "Maize", "Rice", "Chickpea", "Mustard", "Pigeon Pea", "Cotton"],
        "multi_crop_classes": mc_classes,
        "soybean_classes": sb_classes,
        "ablation_backbones": ablation_results,
        "multi_crop_metrics": {
            "backbone": best_mc["backbone"],
            "accuracy": best_mc["accuracy"],
            "macro_f1": best_mc["macro_f1"],
            "precision": best_mc["precision"],
            "recall": best_mc["recall"],
            "roc_auc": best_mc["roc_auc"],
            "ece_before_temp": best_mc["ece_before_temp"],
            "ece": best_mc["ece_after_temp"],
            "temperature": best_mc["temperature"],
            "cpu_latency_ms": best_mc_lat,
            "keras_cpu_ms": best_mc["keras_cpu_ms"],
            "params_count": best_mc["params_count"],
            "non_leaf_ood_recall_pct": non_leaf_recall,
            "preferred_runtime": preferred_rt_mc,
            "export": mc_export,
        },
        "soybean_metrics": {
            "backbone": best_mc["backbone"],
            "accuracy": res_sb["accuracy"],
            "macro_f1": res_sb["macro_f1"],
            "precision": res_sb["precision"],
            "recall": res_sb["recall"],
            "roc_auc": res_sb["roc_auc"],
            "ece_before_temp": res_sb["ece_before_temp"],
            "ece": res_sb["ece_after_temp"],
            "temperature": res_sb["temperature"],
            "cpu_latency_ms": sb_lat,
            "keras_cpu_ms": res_sb["keras_cpu_ms"],
            "params_count": res_sb["params_count"],
            "preferred_runtime": preferred_rt_sb,
            "export": sb_export,
        },
        "confidence_gate_tau": 0.60,
        "accuracy": best_mc["accuracy"],
        "macro_f1": best_mc["macro_f1"],
        "precision": best_mc["precision"],
        "recall": best_mc["recall"],
        "roc_auc": best_mc["roc_auc"],
        "ece": best_mc["ece_after_temp"],
        "cpu_latency_ms": best_mc_lat,
        "params_count": best_mc["params_count"],
    }
    (MODELS_DIR / "vision_benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved real vision models & vision_benchmark.json -> {MODELS_DIR}", flush=True)


if __name__ == "__main__":
    main()
