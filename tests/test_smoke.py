"""Smoke tests run by CI on every push: artifacts load, input validation works,
a prediction and both explanations come back, and the app renders end to end."""
import math
from pathlib import Path

import pandas as pd
import pytest

from src.explain import Explainer
from src.features import default_row, feature_names, feature_specs
from src.model_io import load_artifacts, predict_proba
from src.validate import validate_row

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def explainer():
    return Explainer(load_artifacts())


def test_artifacts_match_schema(explainer):
    assert set(explainer.features) == set(feature_names())


def test_validation_accepts_defaults_and_rejects_bad_input():
    values = default_row().iloc[0].to_dict()
    row, errors = validate_row(values)
    assert errors == [] and list(row.columns) == feature_names()

    num = next(f for f in feature_specs() if f["type"] != "categorical")
    cat = next(f for f in feature_specs() if f["type"] == "categorical")
    bad = {**values, num["name"]: num["max"] + 1, cat["name"]: "not-a-category"}
    row, errors = validate_row(bad)
    assert row is None and len(errors) == 2


def test_prediction_is_a_probability(explainer):
    p = predict_proba(explainer.art, default_row()).iloc[0]
    assert 0.0 <= p <= 1.0


def test_explanations(explainer):
    res = explainer.explain(default_row(), seed=0, num_samples=1000)
    assert math.isclose(res["proba"], res["lime"]["model_pred"], abs_tol=1e-9)
    assert res["shap"]["abs_error"] < 1e-3
    assert set(res["shap"]["values"]) == set(feature_names())
    assert 0 <= res["agreement"]["topk_agreement"] <= 1


def test_app_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception
    at.button[0].click().run()          # submit the form with default values
    assert not at.exception
    assert any("Prediction" in h.value for h in at.header)
