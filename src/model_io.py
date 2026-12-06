"""Saving and loading artifacts, and the one shared prediction function.

A calls save_artifacts() at the end of training. The app and B's code only
ever call load_artifacts() / predict_proba(). Nothing here trains a model.
"""
from __future__ import annotations

import json
import platform
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import version

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src import config
from src.features import feature_names


@dataclass
class Artifacts:
    pipeline: Pipeline          # steps: "prep" (ColumnTransformer) -> "model" (classifier)
    background: pd.DataFrame    # encoded rows for SHAP
    lime_train: pd.DataFrame    # encoded rows for LIME
    metadata: dict

    @property
    def prep(self):
        return self.pipeline.named_steps["prep"]

    @property
    def model(self):
        return self.pipeline.named_steps["model"]

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", 0.5))


def load_artifacts() -> Artifacts:
    return Artifacts(
        pipeline=joblib.load(config.MODEL_PATH),
        background=joblib.load(config.BACKGROUND_PATH),
        lime_train=joblib.load(config.LIME_TRAIN_PATH),
        metadata=json.loads(config.METADATA_PATH.read_text(encoding="utf-8")),
    )


def predict_proba(art: Artifacts, raw: pd.DataFrame) -> pd.Series:
    """P(readmitted within 30 days) for raw (un-encoded) rows. LIME and SHAP explain THIS output."""
    return pd.Series(art.pipeline.predict_proba(raw[feature_names()])[:, 1], index=raw.index)


def save_artifacts(pipeline: Pipeline, X_train_raw: pd.DataFrame, X_test_raw: pd.DataFrame,
                   y_test: pd.Series, *, trained_on: str, threshold: float = 0.5,
                   test_metrics: dict | None = None, notes: str = "",
                   n_background: int = 100, n_lime: int = 1000, n_test_sample: int = 500,
                   random_state: int = config.RANDOM_STATE) -> None:
    """Write every file the app needs. Call once, after the final model is fitted on training data."""
    config.ARTIFACTS.mkdir(exist_ok=True)
    prep = pipeline.named_steps["prep"]
    enc_train = prep.transform(X_train_raw[feature_names()])

    joblib.dump(pipeline, config.MODEL_PATH, compress=3)
    joblib.dump(enc_train.sample(min(n_background, len(enc_train)), random_state=random_state),
                config.BACKGROUND_PATH)
    joblib.dump(enc_train.sample(min(n_lime, len(enc_train)), random_state=random_state),
                config.LIME_TRAIN_PATH)

    sample = X_test_raw[feature_names()].copy()
    sample["label"] = y_test.values
    sample.sample(min(n_test_sample, len(sample)), random_state=random_state) \
          .to_csv(config.TEST_SAMPLE_PATH, index=False)

    meta = {
        "trained_on": trained_on,
        "model_class": type(pipeline.named_steps["model"]).__name__,
        "threshold": threshold,
        "test_metrics": test_metrics or {},
        "notes": notes,
        "n_train_rows": int(len(X_train_raw)),
        "saved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "versions": {p: version(p) for p in
                     ["scikit-learn", "lightgbm", "shap", "lime", "pandas", "numpy"]},
    }
    config.METADATA_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
