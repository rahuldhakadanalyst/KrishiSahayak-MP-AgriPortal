"""
train_model.py - Step 2: train the Random Forest crop recommender.

  python train_model.py                    # paper's settings (200 trees, max depth 18, min leaf 2)
  python train_model.py --features full    # use all 13 input columns instead of the paper's 7
  python train_model.py --tune             # 5-fold CV grid search on the TRAINING rows only

Writes
  models/crop_rf_pipeline.joblib        scaler + one-hot encoder + forest, saved as ONE object
  models/model_metadata.json            features, classes, settings, split sizes, accuracies
  reports/splits/{train,val,test}.csv   the exact rows used, so evaluate.py tests the same data
"""
import argparse
import json
from datetime import datetime

import joblib
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

import config as C
import preprocess as P


def make_pipeline(numeric, categorical, rf_params=None):
    """Preprocessing + forest in one Pipeline. Fitting it fits the scaler/encoder on training rows only."""
    params = {**C.RF_PARAMS, **(rf_params or {})}
    return Pipeline([
        ("prep", P.build_preprocessor(numeric, categorical)),
        ("rf", RandomForestClassifier(**params, random_state=C.RANDOM_STATE, n_jobs=-1)),
    ])


def train(feature_set=C.DEFAULT_FEATURE_SET, tune=False):
    numeric, categorical = P.get_features(feature_set)

    raw = P.load_dataset()
    P.audit(raw)
    df, quarantined = P.clean(raw, numeric, categorical)
    X_train, X_val, X_test, y_train, y_val, y_test = P.split(df, numeric, categorical)

    tuned_cv = None
    if tune:
        search = GridSearchCV(
            make_pipeline(numeric, categorical),
            param_grid={f"rf__{k}": v for k, v in C.TUNE_GRID.items()},
            cv=StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=C.RANDOM_STATE),
            scoring="accuracy",
            n_jobs=1,                      # the forest already uses all cores
        )
        search.fit(X_train, y_train)       # validation and test rows are never touched here
        model = search.best_estimator_
        tuned_cv = float(search.best_score_)
        print(f"\nGrid search best settings: {search.best_params_}  (5-fold CV accuracy {tuned_cv:.4f})")
    else:
        model = make_pipeline(numeric, categorical)
        model.fit(X_train, y_train)

    rf = model.named_steps["rf"]
    train_acc = accuracy_score(y_train, model.predict(X_train))
    val_acc = accuracy_score(y_val, model.predict(X_val))
    print(f"\nTrain accuracy: {train_acc:.4f}   Validation accuracy: {val_acc:.4f}")
    print("Test accuracy is NOT printed here on purpose; evaluate.py reports it.")

    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, C.MODEL_DIR / "crop_rf_pipeline.joblib")

    split_dir = C.REPORT_DIR / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    for name, X, y in [("train", X_train, y_train), ("val", X_val, y_val), ("test", X_test, y_test)]:
        X.assign(**{C.TARGET: y.to_numpy()}).to_csv(split_dir / f"{name}.csv", index=False)

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "feature_set": feature_set,
        "numeric": numeric,
        "categorical": categorical,
        "classes": [str(c) for c in model.classes_],
        "rf_params": {k: rf.get_params()[k]
                      for k in ["n_estimators", "max_depth", "min_samples_leaf", "max_features"]},
        "tuned": tune,
        "tuned_cv_accuracy": tuned_cv,
        "data_path": str(C.DATA_PATH),
        "rows_loaded": len(raw),
        "rows_used": len(df),
        "rows_quarantined": len(quarantined),
        "split_sizes": {"train": len(y_train), "val": len(y_val), "test": len(y_test)},
        "train_accuracy": round(float(train_acc), 4),
        "val_accuracy": round(float(val_acc), 4),
    }
    (C.MODEL_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved model    -> {C.MODEL_DIR / 'crop_rf_pipeline.joblib'}")
    print(f"Saved metadata -> {C.MODEL_DIR / 'model_metadata.json'}")
    return model, meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the crop recommendation Random Forest.")
    parser.add_argument("--features", choices=list(C.FEATURE_SETS), default=C.DEFAULT_FEATURE_SET)
    parser.add_argument("--tune", action="store_true", help="5-fold CV grid search on training rows")
    args = parser.parse_args()
    train(args.features, args.tune)
