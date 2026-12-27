"""
train_all_crop_models.py — Multi-Model & Multi-Dataset Crop Recommendation Arena.

Combines:
  1. Global Benchmark Dataset (datasets/Crop_recommendation.csv — 2,200 rows, 22 global crops)
  2. Madhya Pradesh Regional Dataset (datasets/mp_crop_dataset.csv — 3,150 rows, 8 MP Kharif/Rabi crops)
  -> Unified Global + MP Dataset (datasets/unified_crop_dataset.csv — 5,350 rows, 25 distinct crops)

Trains & benchmarks ALL major Crop Recommendation ML algorithms:
  - Random Forest (RF)
  - Extra Trees (ET)
  - XGBoost (if installed)
  - LightGBM (if installed)
  - Gradient Boosting (GB)
  - HistGradientBoosting (HGB)
  - Support Vector Machine (SVM - RBF Kernel)
  - K-Nearest Neighbors (KNN)
  - Gaussian Naive Bayes (GNB)
  - Multi-Layer Perceptron Neural Network (MLP)
  - Decision Tree (CART)
  - Logistic Regression (Multinomial)
  - Soft-Voting Meta-Ensemble (RF + ET + GB/XGB + SVM + MLP)
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
DATASETS_DIR = BASE_DIR / "datasets"
SAVED_MODELS_DIR = BASE_DIR / "saved_models"

MP_DATASET_PATH = DATASETS_DIR / "mp_crop_dataset.csv"
GLOBAL_DATASET_PATH = DATASETS_DIR / "Crop_recommendation.csv"
UNIFIED_DATASET_PATH = DATASETS_DIR / "unified_crop_dataset.csv"

LABEL_NORMALIZATION = {
    "rice": "Rice",
    "maize": "Maize",
    "chickpea": "Chickpea",
    "kidneybeans": "Kidney Beans",
    "pigeonpeas": "Pigeon Pea",
    "mothbeans": "Moth Beans",
    "mungbean": "Mung Bean",
    "blackgram": "Black Gram",
    "lentil": "Lentil",
    "pomegranate": "Pomegranate",
    "banana": "Banana",
    "mango": "Mango",
    "grapes": "Grapes",
    "watermelon": "Watermelon",
    "muskmelon": "Muskmelon",
    "apple": "Apple",
    "orange": "Orange",
    "papaya": "Papaya",
    "coconut": "Coconut",
    "cotton": "Cotton",
    "jute": "Jute",
    "coffee": "Coffee",
}


def build_candidate_models() -> Dict[str, Any]:
    """Instantiate all major crop recommendation ML models."""
    models: Dict[str, Any] = {
        "random_forest": ("Random Forest (150 Trees)", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
        "extra_trees": ("Extra Trees (150 Trees)", ExtraTreesClassifier(n_estimators=150, random_state=42, n_jobs=-1)),
        "gradient_boosting": ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, random_state=42)),
        "hist_gradient_boosting": ("HistGradientBoosting", HistGradientBoostingClassifier(max_iter=120, random_state=42)),
        "svm": ("SVM (RBF Kernel)", SVC(kernel="rbf", C=3.0, probability=True, random_state=42)),
        "knn": ("K-Nearest Neighbors (k=7)", KNeighborsClassifier(n_neighbors=7)),
        "naive_bayes": ("Gaussian Naive Bayes", GaussianNB()),
        "mlp": ("MLP Neural Network", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=350, random_state=42)),
        "decision_tree": ("Decision Tree (CART)", DecisionTreeClassifier(random_state=42)),
        "logistic_regression": ("Logistic Regression", LogisticRegression(max_iter=600, random_state=42)),
    }

    try:
        from xgboost import XGBClassifier
        models["xgboost"] = (
            "XGBoost Classifier",
            XGBClassifier(n_estimators=120, max_depth=6, learning_rate=0.1, eval_metric="mlogloss", random_state=42, n_jobs=-1),
        )
    except ImportError:
        pass

    try:
        from lightgbm import LGBMClassifier
        models["lightgbm"] = (
            "LightGBM Classifier",
            LGBMClassifier(n_estimators=120, learning_rate=0.1, random_state=42, verbose=-1, n_jobs=-1),
        )
    except ImportError:
        pass

    return models


def evaluate_models(
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Train, benchmark, and ensemble all candidate models."""
    candidates = build_candidate_models()
    trained: Dict[str, Any] = {}
    metrics: List[Dict[str, Any]] = []

    for key, (display_name, clf) in candidates.items():
        t_train = time.perf_counter()
        clf.fit(X_train, y_train)
        train_ms = round((time.perf_counter() - t_train) * 1000, 1)

        t_inf = time.perf_counter()
        preds = clf.predict(X_test)
        inf_ms = round(((time.perf_counter() - t_inf) / max(1, len(X_test))) * 1000, 3)

        acc = round(float(accuracy_score(y_test, preds)) * 100, 2)
        f1 = round(float(f1_score(y_test, preds, average="macro", zero_division=0)) * 100, 2)
        prec = round(float(precision_score(y_test, preds, average="macro", zero_division=0)) * 100, 2)
        rec = round(float(recall_score(y_test, preds, average="macro", zero_division=0)) * 100, 2)

        trained[key] = clf
        metrics.append({
            "key": key,
            "name": display_name,
            "accuracy": acc,
            "macro_f1": f1,
            "precision": prec,
            "recall": rec,
            "train_ms": train_ms,
            "latency_ms_per_sample": inf_ms,
        })

    # Build Soft-Voting Meta-Ensemble from top performing diverse models
    ensemble_keys = [k for k in ["random_forest", "extra_trees", "xgboost", "lightgbm", "gradient_boosting", "svm", "mlp"] if k in trained]
    estimators = [(k, candidates[k][1]) for k in ensemble_keys]
    # Re-instantiate fresh estimators inside VotingClassifier or fit directly
    fresh_candidates = build_candidate_models()
    ensemble = VotingClassifier(
        estimators=[(k, fresh_candidates[k][1]) for k in ensemble_keys],
        voting="soft",
        n_jobs=-1,
    )
    t_train = time.perf_counter()
    ensemble.fit(X_train, y_train)
    train_ms = round((time.perf_counter() - t_train) * 1000, 1)

    t_inf = time.perf_counter()
    ens_preds = ensemble.predict(X_test)
    inf_ms = round(((time.perf_counter() - t_inf) / max(1, len(X_test))) * 1000, 3)

    trained["ensemble"] = ensemble
    metrics.append({
        "key": "ensemble",
        "name": f"Soft-Voting Meta-Ensemble ({len(ensemble_keys)} Models)",
        "accuracy": round(float(accuracy_score(y_test, ens_preds)) * 100, 2),
        "macro_f1": round(float(f1_score(y_test, ens_preds, average="macro", zero_division=0)) * 100, 2),
        "precision": round(float(precision_score(y_test, ens_preds, average="macro", zero_division=0)) * 100, 2),
        "recall": round(float(recall_score(y_test, ens_preds, average="macro", zero_division=0)) * 100, 2),
        "train_ms": train_ms,
        "latency_ms_per_sample": inf_ms,
    })

    metrics.sort(key=lambda m: (m["accuracy"], m["macro_f1"]), reverse=True)
    return trained, metrics


def main() -> None:
    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Train & Benchmark on MP Regional Dataset (3,150 rows, 8 crops)
    # ------------------------------------------------------------------
    mp_df = pd.read_csv(MP_DATASET_PATH)
    dist_enc = LabelEncoder().fit(mp_df["district"])
    seas_enc = LabelEncoder().fit(mp_df["season"])
    irrig_enc = LabelEncoder().fit(mp_df["irrigation"])
    crop_enc = LabelEncoder().fit(mp_df["crop"])

    num_cols = ["N", "P", "K", "pH", "temperature", "humidity", "rainfall"]
    scaler_mp = StandardScaler()
    X_num_mp = scaler_mp.fit_transform(mp_df[num_cols].values)
    X_cat_mp = np.column_stack([
        dist_enc.transform(mp_df["district"]),
        seas_enc.transform(mp_df["season"]),
        irrig_enc.transform(mp_df["irrigation"]),
    ])
    X_mp = np.hstack([X_num_mp, X_cat_mp])
    y_mp = crop_enc.transform(mp_df["crop"])

    X_tr, X_te, y_tr, y_te = train_test_split(X_mp, y_mp, test_size=0.2, stratify=y_mp, random_state=42)
    mp_trained, mp_metrics = evaluate_models(X_tr, X_te, y_tr, y_te)

    # Save multi-model MP bundle
    joblib.dump({
        "models": mp_trained,
        "scaler": scaler_mp,
        "district_encoder": dist_enc,
        "season_encoder": seas_enc,
        "irrigation_encoder": irrig_enc,
        "crop_encoder": crop_enc,
        "classes": list(crop_enc.classes_),
    }, SAVED_MODELS_DIR / "all_crop_models.pkl", compress=3)

    # ------------------------------------------------------------------
    # 2. Merge Global Kaggle (2,200) + MP (3,150) = 5,350 Unified Dataset
    # ------------------------------------------------------------------
    global_metrics: List[Dict[str, Any]] = []
    unified_crops_count = 0
    unified_rows_count = 0

    if GLOBAL_DATASET_PATH.exists():
        g_df = pd.read_csv(GLOBAL_DATASET_PATH)
        g_df_norm = pd.DataFrame({
            "N": g_df["N"],
            "P": g_df["P"],
            "K": g_df["K"],
            "pH": g_df["ph"],
            "temperature": g_df["temperature"],
            "humidity": g_df["humidity"],
            "rainfall": g_df["rainfall"],
            "crop": g_df["label"].map(lambda x: LABEL_NORMALIZATION.get(str(x).lower(), str(x).title())),
            "source": "Global_Kaggle_2200",
        })
        mp_df_norm = mp_df[["N", "P", "K", "pH", "temperature", "humidity", "rainfall", "crop"]].copy()
        mp_df_norm["source"] = "MP_Regional_3150"

        unified_df = pd.concat([g_df_norm, mp_df_norm], ignore_index=True)
        unified_df.to_csv(UNIFIED_DATASET_PATH, index=False)
        unified_rows_count = len(unified_df)
        unified_crops_count = int(unified_df["crop"].nunique())

        u_crop_enc = LabelEncoder().fit(unified_df["crop"])
        scaler_u = StandardScaler()
        X_u = scaler_u.fit_transform(unified_df[num_cols].values)
        y_u = u_crop_enc.transform(unified_df["crop"])

        Xu_tr, Xu_te, yu_tr, yu_te = train_test_split(X_u, y_u, test_size=0.2, stratify=y_u, random_state=42)
        u_trained, global_metrics = evaluate_models(Xu_tr, Xu_te, yu_tr, yu_te)

        joblib.dump({
            "models": u_trained,
            "scaler": scaler_u,
            "crop_encoder": u_crop_enc,
            "classes": list(u_crop_enc.classes_),
        }, SAVED_MODELS_DIR / "global_crop_models.pkl", compress=3)

    benchmark_payload = {
        "datasets": {
            "mp_regional": {"rows": len(mp_df), "crops": int(mp_df["crop"].nunique()), "file": "datasets/mp_crop_dataset.csv"},
            "global_kaggle": {"rows": 2200 if GLOBAL_DATASET_PATH.exists() else 0, "crops": 22 if GLOBAL_DATASET_PATH.exists() else 0, "file": "datasets/Crop_recommendation.csv"},
            "unified_total": {"rows": unified_rows_count, "crops": unified_crops_count, "file": "datasets/unified_crop_dataset.csv"},
        },
        "mp_regional_benchmark": mp_metrics,
        "unified_global_benchmark": global_metrics,
    }
    (SAVED_MODELS_DIR / "model_benchmark.json").write_text(json.dumps(benchmark_payload, indent=2), encoding="utf-8")

    print(f"Trained {len(mp_metrics)} models on MP Regional ({len(mp_df)} rows) and {len(global_metrics)} models on Unified Global+MP ({unified_rows_count} rows, {unified_crops_count} crops).")
    print("\n--- Top MP Regional Models ---")
    for m in mp_metrics[:6]:
        print(f"  {m['name']}: Acc={m['accuracy']}% | F1={m['macro_f1']}% | Lat={m['latency_ms_per_sample']}ms")
    print("\n--- Top Unified Global+MP Models ---")
    for m in global_metrics[:6]:
        print(f"  {m['name']}: Acc={m['accuracy']}% | F1={m['macro_f1']}% | Lat={m['latency_ms_per_sample']}ms")


if __name__ == "__main__":
    main()
