"""
evaluate.py - Step 3: how good is the model, and can we trust that number?

  python evaluate.py

Uses the SAVED model and the SAVED splits, so it tests exactly what train_model.py produced.
Writes  reports/evaluation_summary.txt, reports/classification_report.txt,
        reports/confusion_matrix.csv, reports/confusion_matrix.png, reports/feature_importance.png
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")                  # draw straight to files; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import config as C
import preprocess as P
import train_model as T

REPORT = []


def say(text=""):
    print(text)
    REPORT.append(text)


def load_artifacts():
    model_path = C.MODEL_DIR / "crop_rf_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError("No trained model found. Run train_model.py first.")
    model = joblib.load(model_path)
    meta = json.loads((C.MODEL_DIR / "model_metadata.json").read_text(encoding="utf-8"))
    splits = {n: pd.read_csv(C.REPORT_DIR / "splits" / f"{n}.csv") for n in ["train", "val", "test"]}
    return model, meta, splits


def scores(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def original_feature(transformed, numeric, categorical):
    """Undo the one-hot names: 'num__N' -> 'N', 'cat__Season_Kharif' -> 'Season'."""
    base = transformed.split("__", 1)[1]
    if base in numeric:
        return base
    for c in categorical:
        if base.startswith(c + "_"):
            return c
    return base


def main():
    model, meta, splits = load_artifacts()
    numeric, categorical = meta["numeric"], meta["categorical"]
    features = numeric + categorical
    Xtr, ytr = splits["train"][features], splits["train"][C.TARGET]
    Xva, yva = splits["val"][features], splits["val"][C.TARGET]
    Xte, yte = splits["test"][features], splits["test"][C.TARGET]
    C.REPORT_DIR.mkdir(parents=True, exist_ok=True)

    say(f"MODEL: Random Forest | feature set '{meta['feature_set']}' | inputs: {features}")
    say(f"Settings: {meta['rf_params']} | split sizes: {meta['split_sizes']}")
    say("")

    # ------------------------------------------------------------ 1. headline test metrics
    y_pred = model.predict(Xte)
    s = scores(yte, y_pred)
    say("1. TEST-SET RESULTS (held out; never used to make any choice)")
    for k, v in s.items():
        say(f"   {k:17s} {v:.4f}")
    report = classification_report(yte, y_pred, zero_division=0, digits=3)
    (C.REPORT_DIR / "classification_report.txt").write_text(report, encoding="utf-8")
    say("   Per-class precision / recall / F1:")
    say(report)

    classes = list(model.classes_)
    cm = pd.DataFrame(confusion_matrix(yte, y_pred, labels=classes), index=classes, columns=classes)
    cm.to_csv(C.REPORT_DIR / "confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(10, 9))
    ConfusionMatrixDisplay.from_predictions(yte, y_pred, labels=classes, ax=ax,
                                            xticks_rotation=45, colorbar=False)
    ax.set_title("Crop recommender - test-set confusion matrix")
    fig.tight_layout()
    fig.savefig(C.REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    n = len(classes)
    pairs = [(classes[i], classes[j], int(cm.iat[i, j]))
             for i in range(n) for j in range(n) if i != j and cm.iat[i, j] > 0]
    pairs.sort(key=lambda t: -t[2])
    say("   Most frequent confusions (true crop -> predicted crop: count):")
    for t, p, k in pairs[:5]:
        say(f"      {t} -> {p}: {k}")
    say("")

    # ------------------------------------------------------------ 2. overfitting
    tr_acc = accuracy_score(ytr, model.predict(Xtr))
    va_acc = accuracy_score(yva, model.predict(Xva))
    gap = tr_acc - s["accuracy"]
    say("2. OVERFITTING CHECK")
    say(f"   train {tr_acc:.4f} | validation {va_acc:.4f} | test {s['accuracy']:.4f}")
    if gap > C.OVERFIT_WARN_GAP:
        say(f"   train - test gap {gap:+.4f} is above the {C.OVERFIT_WARN_GAP} guideline in config.py.")
        say("   A forest always fits its own training rows closely, so a gap is expected; what matters")
        say("   is that the cross-validation and test scores agree with each other (next line).")
    else:
        say(f"   train - test gap {gap:+.4f} is within the {C.OVERFIT_WARN_GAP} guideline.")
    cv_model = T.make_pipeline(numeric, categorical, rf_params=meta["rf_params"])
    cv_scores = cross_val_score(cv_model, Xtr, ytr, scoring="accuracy",
                                cv=StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE))
    say(f"   {C.CV_FOLDS}-fold CV on training rows: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f} "
        f"(folds: {np.round(cv_scores, 3).tolist()})")
    say("")

    # ------------------------------------------------------------ 3. leakage checks
    prep = model.named_steps["prep"]
    scaler = prep.named_transformers_["num"]
    overlap = len(Xte.merge(Xtr.drop_duplicates(), how="inner"))
    scaler_on_train = bool(np.allclose(scaler.mean_, Xtr[numeric].mean().to_numpy()))
    share_gap = (ytr.value_counts(normalize=True) - yte.value_counts(normalize=True)).abs().max()
    say("3. LEAKAGE CHECKS")
    say(f"   test rows that also appear exactly in train: {overlap}  (should be 0)")
    say(f"   scaler means equal the TRAINING means: {scaler_on_train}  (True = test rows did not leak into scaling)")
    say(f"   largest class-share difference, train vs test: {share_gap:.4f}  (small = stratification worked)")
    say("")

    # ------------------------------------------------------------ 4. baselines
    season_only = Pipeline([
        ("prep", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                                     ["Season"])])),
        ("rf", RandomForestClassifier(n_estimators=200, random_state=C.RANDOM_STATE, n_jobs=-1)),
    ])
    logistic = Pipeline([("prep", P.build_preprocessor(numeric, categorical)),
                         ("lr", LogisticRegression(max_iter=2000))])
    rows = []
    for name, est, cols in [
        ("Majority class (guess the most common crop)", DummyClassifier(strategy="most_frequent"), features),
        ("Season only, Random Forest", season_only, ["Season"]),
        ("Logistic regression, same inputs", logistic, features),
    ]:
        est.fit(Xtr[cols], ytr)
        pred = est.predict(Xte[cols])
        rows.append((name, accuracy_score(yte, pred), f1_score(yte, pred, average="macro", zero_division=0)))
    rows.append(("Random Forest (this model)", s["accuracy"], s["f1_macro"]))
    say("4. BASELINES (is the forest doing real work, or is one feature doing everything?)")
    say(f"   {'model':46s} {'accuracy':>9s} {'macro F1':>9s}")
    for name, acc, f1 in rows:
        say(f"   {name:46s} {acc:9.4f} {f1:9.4f}")
    say("")

    # ------------------------------------------------------------ 5. feature importance
    names = prep.get_feature_names_out()
    impurity = pd.Series(model.named_steps["rf"].feature_importances_, index=names)
    grouped = impurity.groupby([original_feature(n, numeric, categorical) for n in names]).sum()
    grouped = grouped.sort_values(ascending=False)
    perm = permutation_importance(model, Xte, yte, n_repeats=10, random_state=C.RANDOM_STATE,
                                  scoring="accuracy", n_jobs=-1)
    perm_s = pd.Series(perm.importances_mean, index=features).sort_values(ascending=False)

    say("5. FEATURE IMPORTANCE")
    say("   Impurity (computed on training rows; one-hot columns added back to their feature):")
    for k, v in grouped.items():
        say(f"      {k:14s} {v:.4f}")
    say("   Permutation (shuffle one column of the TEST rows; the accuracy drop is the importance):")
    for k, v in perm_s.items():
        say(f"      {k:14s} {v:.4f}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    grouped.plot.barh(ax=axes[0], color="#2e7d32")
    axes[0].invert_yaxis()
    axes[0].set_title("Impurity importance (training rows)")
    perm_s.plot.barh(ax=axes[1], color="#1565c0")
    axes[1].invert_yaxis()
    axes[1].set_title("Permutation importance (test rows)")
    fig.tight_layout()
    fig.savefig(C.REPORT_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)
    say("")

    # ------------------------------------------------------------ 6. read before quoting
    say("6. READ THIS BEFORE QUOTING THE ACCURACY")
    say("   The rows are SYNTHETIC. Each crop was drawn from assumed mean/SD values, and the generator's")
    say("   overlap settings were tuned to land near 94-98%. This number shows that the pipeline works;")
    say("   it does not show how the model would do on real Soil Health Card or farm records.")

    (C.REPORT_DIR / "evaluation_summary.txt").write_text("\n".join(REPORT), encoding="utf-8")
    print("\nSaved reports/evaluation_summary.txt, classification_report.txt, confusion_matrix.csv/.png, feature_importance.png")


if __name__ == "__main__":
    main()
