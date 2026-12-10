"""Loading the final artifacts for inference. Nothing here trains a model.

Reads only files that A's src/train.py writes:
  artifacts/model.joblib, background.joblib, lime_train.joblib, schema.json
  experiments/test_results.json (optional: test scores shown in the app sidebar)
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
SCHEMA_PATH = ARTIFACTS / "schema.json"
TEST_RESULTS_PATH = ROOT / "experiments" / "test_results.json"


def load_schema() -> dict:
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        return json.load(f)


@dataclass
class Artifacts:
    pipeline: Pipeline          # steps: "prep" (impute + encode) -> "model" (LightGBM)
    background: pd.DataFrame    # 100 encoded training rows for SHAP
    lime_train: pd.DataFrame    # 1000 encoded training rows for LIME
    metadata: dict              # schema.json, plus test results when available

    @property
    def prep(self):
        return self.pipeline.named_steps["prep"]

    @property
    def model(self):
        return self.pipeline.named_steps["model"]

    @property
    def threshold(self) -> float:
        return float(self.metadata["threshold"])


def load_artifacts() -> Artifacts:
    metadata = load_schema()
    if TEST_RESULTS_PATH.exists():
        metadata["test_results"] = json.loads(TEST_RESULTS_PATH.read_text(encoding="utf-8"))
    return Artifacts(
        pipeline=joblib.load(ARTIFACTS / "model.joblib"),
        background=joblib.load(ARTIFACTS / "background.joblib"),
        lime_train=joblib.load(ARTIFACTS / "lime_train.joblib"),
        metadata=metadata,
    )


def predict_proba(art: Artifacts, raw: pd.DataFrame) -> pd.Series:
    """P(readmitted within 30 days) for raw rows. LIME and SHAP explain this same output."""
    cols = art.metadata["feature_order"]
    return pd.Series(art.pipeline.predict_proba(raw[cols])[:, 1], index=raw.index)
