"""Make STAND-IN artifacts so the app, CI and explanation code can be built before A's model exists.

  * If data/diabetic_data.csv exists, trains a quick LightGBM on the real data.
  * Otherwise trains on SYNTHETIC rows drawn from schema.json (fake data, fake model).

Either way the files have the exact names and format of the real ones, so when A
runs the real training the app needs no changes. Delete this script once v0 lands.

Run from the repo root:  python -m scripts.make_dummy_model
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src import config
from src.features import build_preprocessor, feature_specs, prepare
from src.model_io import save_artifacts


def synthetic_data(n: int = 20000, seed: int = config.RANDOM_STATE) -> tuple[pd.DataFrame, pd.Series]:
    """Fake patients with a made-up risk rule, only so explanations have some structure."""
    rng = np.random.default_rng(seed)
    cols = {}
    for spec in feature_specs():
        if spec["type"] == "categorical":
            cats = spec["categories"]
            p = np.linspace(2, 1, len(cats))
            cols[spec["name"]] = rng.choice(cats, size=n, p=p / p.sum())
        else:
            lam = max(spec["default"], 0.3)
            cols[spec["name"]] = np.clip(rng.poisson(lam, n), spec["min"], spec["max"])
    X = pd.DataFrame(cols)
    logit = (-2.6 + 0.55 * X["number_inpatient"] + 0.25 * X["number_emergency"]
             + 0.05 * X["time_in_hospital"] + 0.03 * X["number_diagnoses"]
             + 0.6 * (X["discharge_disposition"] == "Care facility")
             + 0.3 * (X["insulin"].isin(["Up", "Down"]))
             - 0.3 * (X["A1Cresult"] == "Norm"))
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int), name="readmitted_30")
    return X, y


def main() -> None:
    if config.RAW_DATA_PATH.exists():
        X, y = prepare(pd.read_csv(config.RAW_DATA_PATH))
        trained_on = "STAND-IN model on real UCI data (quick, untuned)"
    else:
        X, y = synthetic_data()
        trained_on = "STAND-IN model on SYNTHETIC data (not real patients; for building the app only)"

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=config.RANDOM_STATE)
    pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15,
                                 random_state=config.RANDOM_STATE, verbose=-1)),
    ])
    pipe.fit(X_tr, y_tr)
    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
    save_artifacts(pipe, X_tr, X_te, y_te, trained_on=trained_on,
                   test_metrics={"roc_auc": round(float(auc), 4)},
                   notes="Replace with A's model (src/train.py).")
    print(f"{trained_on}\nrows={len(X)}  test ROC-AUC={auc:.3f}\nartifacts written to {config.ARTIFACTS}")


if __name__ == "__main__":
    main()
