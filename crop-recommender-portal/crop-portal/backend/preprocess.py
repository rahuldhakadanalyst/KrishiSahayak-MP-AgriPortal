"""
preprocess.py - Step 1: audit the data, clean it, split it, and build the scaler/encoder.

Run on its own to print the data audit:   python preprocess.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config as C


def get_features(name=C.DEFAULT_FEATURE_SET):
    """Return (numeric_columns, categorical_columns) for a feature-set name."""
    f = C.FEATURE_SETS[name]
    return list(f["numeric"]), list(f["categorical"])


def load_dataset(path=C.DATA_PATH):
    """Read one CSV, or every CSV in a folder (the generator's datasets/individual_crops/ files)."""
    path = Path(path)
    if path.is_dir():
        files = sorted(path.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files in {path}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    else:
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}. Run generate_crop_datasets.py first.")
        df = pd.read_csv(path)
    missing = [c for c in C.ALL_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    return df[C.ALL_COLUMNS].copy()


def audit(df, save=True):
    """Print and save a data-quality report. It only looks; it changes nothing."""
    lines = []
    add = lines.append
    add(f"Rows: {len(df)}   Columns: {df.shape[1]}")
    add("\nColumn types:\n" + df.dtypes.to_string())
    add("\nMissing values per column:\n" + df.isna().sum().to_string())
    add(f"\nExact duplicate rows: {int(df.duplicated().sum())}")

    counts = df[C.TARGET].value_counts()
    add(f"\nClass counts ({counts.size} crops):\n" + counts.to_string())
    add(f"Imbalance ratio (largest / smallest class): {counts.max() / counts.min():.2f}")

    add("")
    for col, allowed in C.CATEGORY_VALUES.items():
        if col in df.columns:
            unknown = int((~df[col].isin(allowed)).sum())
            add(f"{col}: {df[col].nunique()} distinct values, unknown values: {unknown}")

    add("\nSeason x Crop (watch this: some crops are only grown in one season):\n"
        + pd.crosstab(df[C.TARGET], df["Season"]).to_string())

    out_of_range = {}
    for col, (lo, hi) in C.VALID_RANGES.items():
        if col in df.columns:
            v = pd.to_numeric(df[col], errors="coerce")
            out_of_range[col] = int(((v < lo) | (v > hi) | v.isna()).sum())
    add("\nOut-of-range or non-numeric values per column (limits in config.VALID_RANGES):\n"
        + pd.Series(out_of_range).to_string())

    add("\nNumeric summary:\n" + df.select_dtypes("number").describe().round(2).T.to_string())
    report = "\n".join(lines)
    print(report)
    if save:
        C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (C.REPORT_DIR / "data_audit.txt").write_text(report, encoding="utf-8")
    return report


def clean(df, numeric, categorical):
    """
    Split rows into usable and quarantined. Nothing is imputed (paper, Sec. III-D).

    A row is quarantined, with the reason stored beside it, if it has:
      - a missing or non-numeric feature or label
      - a value outside config.VALID_RANGES (for example pH 14.2 or negative N)
      - a category that is not in config.CATEGORY_VALUES
      - an exact duplicate of an earlier row (duplicates can leak between train and test)
    """
    df = df.copy()
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    checks = []   # list of (boolean Series, reason text)
    for col in numeric:
        lo, hi = C.VALID_RANGES[col]
        checks.append((df[col].isna(), f"{col} missing or non-numeric"))
        checks.append((df[col].notna() & ((df[col] < lo) | (df[col] > hi)), f"{col} outside {lo}-{hi}"))
    for col in categorical:
        present = df[col].notna()
        values = df[col].astype(str).str.strip()
        checks.append((~present, f"{col} missing"))
        checks.append((present & ~values.isin(C.CATEGORY_VALUES[col]), f"{col} unknown category"))
    checks.append((df[C.TARGET].isna(), f"{C.TARGET} missing"))
    checks.append((df.duplicated(), "exact duplicate row"))

    reasons = [[] for _ in range(len(df))]
    for mask, text in checks:
        for i in np.flatnonzero(mask.to_numpy(dtype=bool)):
            reasons[i].append(text)
    bad = np.array([len(r) > 0 for r in reasons], dtype=bool)

    quarantined = df[bad].copy()
    quarantined["reason"] = ["; ".join(reasons[i]) for i in np.flatnonzero(bad)]
    clean_df = df[~bad].reset_index(drop=True)

    print(f"Clean rows: {len(clean_df)}   quarantined: {len(quarantined)}")
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)
    quarantine_file = C.REPORT_DIR / "quarantined_rows.csv"
    if len(quarantined):
        quarantined.to_csv(quarantine_file, index=False)
    elif quarantine_file.exists():
        quarantine_file.unlink()
    return clean_df, quarantined


def split(df, numeric, categorical):
    """Stratified 70/15/15 split by crop. Returns X_train, X_val, X_test, y_train, y_val, y_test."""
    X = df[numeric + categorical]
    y = df[C.TARGET]
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_STATE)
    val_share = C.VAL_SIZE / (1 - C.TEST_SIZE)      # 15% of the whole = about 17.6% of what is left
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=val_share, stratify=y_rest, random_state=C.RANDOM_STATE)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(numeric, categorical):
    """
    z-score scaling for numbers (paper Eq. 1) and one-hot encoding for categories (paper Sec. III-D).
    This object is placed INSIDE the model pipeline, so it is fitted on training rows only.
    """
    return ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
    ])


if __name__ == "__main__":
    raw = load_dataset()
    audit(raw)
    numeric, categorical = get_features()
    clean_df, _ = clean(raw, numeric, categorical)
    X_train, X_val, X_test, y_train, y_val, y_test = split(clean_df, numeric, categorical)
    print(f"\nSplit sizes -> train: {len(X_train)}  validation: {len(X_val)}  test: {len(X_test)}")
    print(f"Features used ({C.DEFAULT_FEATURE_SET} set): {numeric + categorical}")
