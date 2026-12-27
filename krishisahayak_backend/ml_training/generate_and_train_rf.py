"""
generate_and_train_rf.py — Generates the 3,150-row Madhya Pradesh Kharif/Rabi
crop dataset (`datasets/mp_crop_dataset.csv`) and trains + persists:
  - `saved_models/rf_crop_model.pkl`
  - `saved_models/soil_scaler.pkl`
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "datasets" / "mp_crop_dataset.csv"
MODELS_DIR = ROOT_DIR / "saved_models"
RF_PATH = MODELS_DIR / "rf_crop_model.pkl"
SCALER_PATH = MODELS_DIR / "soil_scaler.pkl"

DISTRICTS = ["Indore", "Guna", "Bhopal", "Ujjain", "Sehore"]
IRRIGATIONS = ["Tubewell", "Rainfed", "Canal", "Drip"]

# Realistic MP agronomic feature distributions per crop (525 rows * 6 crops = 3,150 rows)
CROP_SPECS = {
    "Soybean": {
        "season": "Kharif",
        "N": (205, 22), "P": (26, 5), "K": (325, 30), "pH": (7.1, 0.35),
        "temp": (27.5, 1.5), "humidity": (76, 5), "rainfall": (920, 90),
        "irrig_weights": [0.35, 0.40, 0.15, 0.10],
    },
    "Maize": {
        "season": "Kharif",
        "N": (260, 26), "P": (32, 6), "K": (285, 28), "pH": (6.7, 0.40),
        "temp": (28.5, 1.6), "humidity": (72, 6), "rainfall": (840, 85),
        "irrig_weights": [0.45, 0.20, 0.20, 0.15],
    },
    "Pigeon Pea": {
        "season": "Kharif",
        "N": (165, 20), "P": (20, 4), "K": (250, 25), "pH": (7.0, 0.45),
        "temp": (29.2, 1.7), "humidity": (66, 6), "rainfall": (740, 80),
        "irrig_weights": [0.15, 0.65, 0.10, 0.10],
    },
    "Wheat": {
        "season": "Rabi",
        "N": (255, 24), "P": (30, 5), "K": (310, 28), "pH": (7.2, 0.35),
        "temp": (18.8, 1.4), "humidity": (47, 5), "rainfall": (55, 15),
        "irrig_weights": [0.50, 0.05, 0.30, 0.15],
    },
    "Chickpea": {
        "season": "Rabi",
        "N": (170, 20), "P": (22, 4), "K": (265, 24), "pH": (7.1, 0.38),
        "temp": (18.2, 1.5), "humidity": (43, 5), "rainfall": (45, 12),
        "irrig_weights": [0.30, 0.45, 0.15, 0.10],
    },
    "Mustard": {
        "season": "Rabi",
        "N": (215, 22), "P": (25, 5), "K": (245, 25), "pH": (6.9, 0.40),
        "temp": (17.5, 1.4), "humidity": (44, 5), "rainfall": (40, 12),
        "irrig_weights": [0.35, 0.35, 0.20, 0.10],
    },
}


def generate_dataset(rows_per_crop: int = 525, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []

    for crop_name, spec in CROP_SPECS.items():
        for i in range(rows_per_crop):
            district = DISTRICTS[i % len(DISTRICTS)]
            irrigation = rng.choice(IRRIGATIONS, p=spec["irrig_weights"])
            N = float(np.clip(rng.normal(*spec["N"]), 60, 450))
            P = float(np.clip(rng.normal(*spec["P"]), 8, 90))
            K = float(np.clip(rng.normal(*spec["K"]), 110, 550))
            pH = float(np.clip(rng.normal(*spec["pH"]), 5.2, 8.8))
            temp = float(np.clip(rng.normal(*spec["temp"]), 12.0, 38.0))
            humidity = float(np.clip(rng.normal(*spec["humidity"]), 25.0, 92.0))
            rainfall = float(np.clip(rng.normal(*spec["rainfall"]), 10.0, 1300.0))

            records.append(
                {
                    "N": round(N, 2),
                    "P": round(P, 2),
                    "K": round(K, 2),
                    "pH": round(pH, 2),
                    "temperature": round(temp, 2),
                    "humidity": round(humidity, 2),
                    "rainfall": round(rainfall, 2),
                    "district": district,
                    "season": spec["season"],
                    "irrigation": irrigation,
                    "crop": crop_name,
                }
            )

    df = pd.DataFrame(records).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATASET_PATH, index=False)
    return df


def train_and_save() -> None:
    df = generate_dataset(rows_per_crop=525, seed=42)
    print(f"Generated dataset with {len(df)} rows -> {DATASET_PATH}")

    district_encoder = LabelEncoder().fit(DISTRICTS)
    season_encoder = LabelEncoder().fit(["Kharif", "Rabi"])
    irrigation_encoder = LabelEncoder().fit(IRRIGATIONS)

    numeric_cols = ["N", "P", "K", "pH", "temperature", "humidity", "rainfall"]
    X_num = df[numeric_cols].to_numpy(dtype=np.float64)
    X_cat = np.column_stack(
        [
            district_encoder.transform(df["district"]),
            season_encoder.transform(df["season"]),
            irrigation_encoder.transform(df["irrigation"]),
        ]
    )
    y = df["crop"].to_numpy()

    X_num_train, X_num_test, X_cat_train, X_cat_test, y_train, y_test = train_test_split(
        X_num, X_cat, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_num_train_s = scaler.fit_transform(X_num_train)
    X_num_test_s = scaler.transform(X_num_test)

    X_train = np.hstack([X_num_train_s, X_cat_train])
    X_test = np.hstack([X_num_test_s, X_cat_test])

    rf_model = RandomForestClassifier(
        n_estimators=150,
        max_depth=14,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    preds = rf_model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Random Forest Test Accuracy: {acc:.4f}")
    print(classification_report(y_test, preds))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": rf_model,
            "district_encoder": district_encoder,
            "season_encoder": season_encoder,
            "irrigation_encoder": irrigation_encoder,
            "numeric_cols": numeric_cols,
            "test_accuracy": float(acc),
        },
        RF_PATH,
    )
    joblib.dump(scaler, SCALER_PATH)
    print(f"Saved RF bundle -> {RF_PATH}")
    print(f"Saved StandardScaler -> {SCALER_PATH}")


if __name__ == "__main__":
    train_and_save()
