"""
server.py - the web layer. Everything ML-related is imported unchanged from your own
predict.py / config.py; this file only turns their functions into HTTP endpoints and
serves the frontend.

Run:
    pip install -r requirements.txt
    python train_model.py      # only needed once, or after you change the dataset
    python server.py
    -> open http://127.0.0.1:5000

Endpoints
    GET  /                         the web app
    GET  /api/meta                 feature set, classes, valid ranges, categories, headline metrics
    GET  /api/report               raw text of reports/evaluation_summary.txt
    GET  /api/report/<file>        confusion_matrix.png / feature_importance.png
    GET  /api/sample-cards         a few ready-made demo soil profiles (Mode 3 quick-fill)
    POST /api/upload-card          upload a one-row CSV to auto-fill the form (Mode 3)
    POST /api/predict              { "record": {...} }  or  { "records": [{...}, ...] }
"""
import io
import re
import traceback
from pathlib import Path

import pandas as pd
from flask import Flask, jsonify, request, send_from_directory

import config as C
import predict as PR

app = Flask(__name__, static_folder=None)
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

# ----------------------------------------------------------------------------- the web app itself
@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


# ----------------------------------------------------------------------------- metadata for the form + evaluation tab
def _parse_headline_metrics(text):
    """Pull a few numbers out of evaluation_summary.txt without assuming its exact layout changes."""
    out = {}
    for key, pattern in {
        "accuracy": r"^\s*accuracy\s+([\d.]+)",
        "precision_macro": r"^\s*precision_macro\s+([\d.]+)",
        "recall_macro": r"^\s*recall_macro\s+([\d.]+)",
        "f1_macro": r"^\s*f1_macro\s+([\d.]+)",
    }.items():
        m = re.search(pattern, text, re.MULTILINE)
        out[key] = float(m.group(1)) if m else None

    m = re.search(r"train\s+([\d.]+)\s*\|\s*validation\s+([\d.]+)\s*\|\s*test\s+([\d.]+)", text)
    if m:
        out["train_accuracy"], out["val_accuracy"] = float(m.group(1)), float(m.group(2))

    m = re.search(r"(\d+)-fold CV on training rows:\s*([\d.]+)\s*\+/-\s*([\d.]+)", text)
    if m:
        out["cv_folds"] = int(m.group(1))
        out["cv_mean"] = float(m.group(2))
        out["cv_std"] = float(m.group(3))

    m = re.search(r"The rows are SYNTHETIC.*?(?=\n\n|\Z)", text, re.DOTALL)
    out["synthetic_note"] = " ".join(m.group(0).split()) if m else None
    return out


@app.get("/api/meta")
def meta():
    try:
        model, md = PR._load()
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503

    report_path = C.REPORT_DIR / "evaluation_summary.txt"
    metrics = _parse_headline_metrics(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}

    numeric, categorical = md["numeric"], md["categorical"]
    return jsonify({
        "feature_set": md["feature_set"],
        "numeric": numeric,
        "categorical": categorical,
        "classes": md["classes"],
        "rf_params": md["rf_params"],
        "split_sizes": md["split_sizes"],
        # ranges/categories for exactly the columns THIS model needs
        "valid_ranges": {c: list(C.VALID_RANGES[c]) for c in numeric},
        "category_values": {c: C.CATEGORY_VALUES[c] for c in categorical},
        # the full schema too, so "Guided" mode can offer District / Soil type / Irrigation
        # for context and typical-value lookups even on a model that doesn't consume them
        "all_valid_ranges": {k: list(v) for k, v in C.VALID_RANGES.items()},
        "all_category_values": C.CATEGORY_VALUES,
        "metrics": metrics,
    })


@app.get("/api/report")
def report_text():
    path = C.REPORT_DIR / "evaluation_summary.txt"
    if not path.exists():
        return jsonify({"error": "No reports/evaluation_summary.txt yet - run evaluate.py first."}), 404
    return app.response_class(path.read_text(encoding="utf-8"), mimetype="text/plain")


@app.get("/api/report/<path:filename>")
def report_file(filename):
    if filename not in {"confusion_matrix.png", "feature_importance.png"}:
        return jsonify({"error": "not found"}), 404
    if not (C.REPORT_DIR / filename).exists():
        return jsonify({"error": "not generated yet - run evaluate.py first."}), 404
    return send_from_directory(C.REPORT_DIR, filename)


# ----------------------------------------------------------------------------- Mode 3: samples + upload
def _sample_cards():
    """A handful of demo rows drawn from the saved test split, features only (no target leaked
    into the label - the crop is tucked under `_hint` so the UI can reveal it on request)."""
    split_path = C.REPORT_DIR / "splits" / "test.csv"
    if not split_path.exists():
        return []
    df = pd.read_csv(split_path)
    _, md = PR._load()
    cols = md["numeric"] + md["categorical"]
    picks = pd.concat([
        g.sample(1, random_state=C.RANDOM_STATE) for _, g in df.groupby(C.TARGET)
    ]).reset_index(drop=True)
    cards = []
    for i, row in picks.iterrows():
        fields = {c: (float(row[c]) if c in md["numeric"] else str(row[c])) for c in cols}
        cards.append({
            "id": f"sample-{i}",
            "label": f"{row['Season']} field sample #{i + 1}",
            "fields": fields,
            "_true_crop": str(row[C.TARGET]),   # not shown until the user asks
        })
    return cards[:6]


@app.get("/api/sample-cards")
def sample_cards():
    try:
        return jsonify({"cards": _sample_cards()})
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 503


@app.post("/api/upload-card")
def upload_card():
    """Auto-fill the form from an uploaded one-row CSV. Images/PDFs are out of scope for this
    prototype (no OCR step was built) - say so plainly rather than guessing at field values."""
    f = request.files.get("file")
    if f is None or f.filename == "":
        return jsonify({"error": "No file received."}), 400

    name = f.filename.lower()
    if not (name.endswith(".csv") or name.endswith(".txt")):
        return jsonify({
            "error": ("This prototype reads a one-row CSV export of a Soil Health Card, not "
                      "scanned images or PDFs (that would need an OCR step this project doesn't "
                      "build). Try the CSV option, or pick one of the sample cards instead.")
        }), 415

    try:
        df = pd.read_csv(io.BytesIO(f.read()))
    except Exception:
        return jsonify({"error": "Could not parse that file as CSV."}), 400
    if df.empty:
        return jsonify({"error": "The CSV has no data rows."}), 400

    row = df.iloc[0]
    found, missing = {}, []
    for col in C.ALL_COLUMNS:
        if col == C.TARGET:
            continue
        if col in df.columns and pd.notna(row[col]):
            found[col] = row[col] if isinstance(row[col], str) else float(row[col])
        else:
            missing.append(col)
    return jsonify({"fields": found, "missing_columns": missing})


# ----------------------------------------------------------------------------- the model itself
@app.post("/api/predict")
def api_predict():
    body = request.get_json(silent=True) or {}
    if "record" in body:
        try:
            result = PR.predict(body["record"])
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 503
        return jsonify(result)
    if "records" in body:
        if not isinstance(body["records"], list) or not body["records"]:
            return jsonify({"error": "`records` must be a non-empty list."}), 400
        try:
            results = PR.predict(body["records"])
        except FileNotFoundError as e:
            return jsonify({"error": str(e)}), 503
        return jsonify({"results": results})
    return jsonify({"error": "Send { \"record\": {...} } or { \"records\": [...] }."}), 400


@app.errorhandler(Exception)
def on_error(e):
    app.logger.error(traceback.format_exc())
    return jsonify({"error": f"{type(e).__name__}: {e}"}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
