"""
predict.py - Step 4: load the saved pipeline and recommend crops.

    from predict import predict
    predict({"N": 290, "P": 21, "K": 330, "pH": 7.1, "Temperature": 26.0,
             "Rainfall": 900, "Season": "Kharif"})     -> one result dict
    predict(df_or_list_of_dicts)                        -> list of result dicts (batch)

Rules, taken from the paper (Sec. III-D, Table I):
  - a missing, non-numeric or out-of-range value is FLAGGED, never filled in
  - a flagged row is never sent to the model
  - confidence = the Random Forest vote share of the top crop (fraction of trees that voted for it)

Run this file directly for a short demo:   python predict.py
"""
import json
from functools import lru_cache

import joblib
import pandas as pd

import config as C


@lru_cache(maxsize=1)
def _load():
    model_path = C.MODEL_DIR / "crop_rf_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError("No trained model found. Run train_model.py first.")
    model = joblib.load(model_path)
    meta = json.loads((C.MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    return model, meta


def _is_blank(value):
    return value is None or pd.isna(value) or str(value).strip() == ""


def _check_row(row, meta):
    """Return the reasons this row cannot be used. An empty list means the row is valid."""
    reasons = []
    for col in meta["numeric"]:
        raw = row.get(col)
        if _is_blank(raw):
            reasons.append(f"{col} is missing")
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            reasons.append(f"{col} is not a number: {raw!r}")
            continue
        lo, hi = C.VALID_RANGES[col]
        if not lo <= value <= hi:
            reasons.append(f"{col}={value:g} is outside the valid range {lo}-{hi}")
    for col in meta["categorical"]:
        raw = row.get(col)
        if _is_blank(raw):
            reasons.append(f"{col} is missing")
        elif str(raw).strip() not in C.CATEGORY_VALUES[col]:
            reasons.append(f"{col}={raw!r} is not a known value")
    return reasons


def _clean_row(row, meta):
    """Keep only the model's inputs, with proper types and no stray spaces."""
    out = {c: float(row[c]) for c in meta["numeric"]}
    out.update({c: str(row[c]).strip() for c in meta["categorical"]})
    return out


def predict(records, top_k=3):
    """
    records : one dict, a list of dicts, or a pandas DataFrame (extra columns are ignored)
    returns : one result dict for a dict input, otherwise a list of result dicts.
              status "valid"   -> recommended_crop, confidence, ranked (top_k crops with scores)
              status "flagged" -> reasons explaining why no recommendation was made
    """
    model, meta = _load()
    single = isinstance(records, dict)
    if single:
        rows = [records]
    elif isinstance(records, pd.DataFrame):
        rows = records.to_dict("records")
    else:
        rows = list(records)

    results = [None] * len(rows)
    ok_idx, ok_rows = [], []
    for i, row in enumerate(rows):
        reasons = _check_row(row, meta)
        if reasons:
            results[i] = {"status": "flagged", "reasons": reasons, "recommended_crop": None,
                          "confidence": None, "ranked": []}
        else:
            ok_idx.append(i)
            ok_rows.append(_clean_row(row, meta))

    if ok_rows:
        X = pd.DataFrame(ok_rows, columns=meta["numeric"] + meta["categorical"])
        proba = model.predict_proba(X)
        classes = model.classes_
        order = proba.argsort(axis=1)[:, ::-1][:, :top_k]
        for j, i in enumerate(ok_idx):
            ranked = [{"crop": str(classes[k]), "score": round(float(proba[j, k]), 3)} for k in order[j]]
            results[i] = {"status": "valid", "reasons": [], "recommended_crop": ranked[0]["crop"],
                          "confidence": ranked[0]["score"], "ranked": ranked}
    return results[0] if single else results


if __name__ == "__main__":
    examples = {
        "1. valid: Kharif soil in Indore (all columns given; the model uses only its own inputs)": {
            "N": 290, "P": 21, "K": 330, "pH": 7.1, "EC": 0.5, "OC": 0.65, "Temperature": 26.0,
            "Humidity": 80, "Rainfall": 900, "Soil_Type": "Black Cotton (Regur)", "District": "Indore",
            "Season": "Kharif", "Irrigation": "Rainfed"},
        "2. flagged: pH 14.2 (the paper's test TC-09)": {
            "N": 290, "P": 21, "K": 330, "pH": 14.2, "Temperature": 26.0, "Rainfall": 900, "Season": "Kharif"},
        "3. flagged: N left blank (the paper's test TC-08; nothing is filled in)": {
            "N": None, "P": 21, "K": 330, "pH": 7.1, "Temperature": 26.0, "Rainfall": 40, "Season": "Rabi"},
        "4. valid: Rabi soil in Guna": {
            "N": 280, "P": 20, "K": 320, "pH": 7.6, "EC": 0.55, "OC": 0.6, "Temperature": 17.0,
            "Humidity": 58, "Rainfall": 40, "Soil_Type": "Alluvial", "District": "Guna",
            "Season": "Rabi", "Irrigation": "Irrigated"},
    }
    for title, record in examples.items():
        print(f"\n--- {title}")
        print(json.dumps(predict(record), indent=2, ensure_ascii=False))

    test_path = C.REPORT_DIR / "splits" / "test.csv"
    if test_path.exists():
        sample = pd.read_csv(test_path).head(5)
        print("\n--- batch of 5 held-out test rows (true crop vs predicted crop)")
        for truth, result in zip(sample[C.TARGET], predict(sample)):
            print(f"   true={truth:11s} predicted={result['recommended_crop']:11s} "
                  f"confidence={result['confidence']}")
