from pathlib import Path
import json
import joblib
import pandas as pd

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

_model = None
_schema = None


def load_model():
    """Load the saved pipeline once and reuse it."""
    global _model
    if _model is None:
        _model = joblib.load(ARTIFACTS / "model.joblib")
    return _model


def load_schema():
    global _schema
    if _schema is None:
        with open(ARTIFACTS / "schema.json") as f:
            _schema = json.load(f)
    return _schema


def predict_proba(raw_df: pd.DataFrame):
    """Probability of readmission within 30 days, one number per row."""
    cols = load_schema()["feature_order"]
    return load_model().predict_proba(raw_df[cols])[:, 1]