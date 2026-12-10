"""Smoke tests run by CI on every push: the final artifacts load, input validation works,
predictions match the saved test results, both explanations come back, and the app renders."""
import json
import math
from pathlib import Path

import pandas as pd
import pytest

from src.explain import LIME_KERNEL_WIDTH, LIME_NUM_FEATURES, LIME_NUM_SAMPLES, LIME_SEED, Explainer
from src.model_io import load_artifacts, load_schema, predict_proba
from src.validate import default_values, validate_row

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def explainer():
    return Explainer(load_artifacts())


@pytest.fixture(scope="module")
def test_rows():
    schema = load_schema()
    dtypes = {f["name"]: str for f in schema["features"] if f["type"] == "category"}
    return pd.read_csv(ROOT / "artifacts" / "test.csv", dtype=dtypes, keep_default_na=False)


def test_schema_and_artifacts_agree(explainer):
    schema = load_schema()
    assert len(schema["feature_order"]) == 30
    assert list(explainer.art.background.columns) == schema["feature_order"]
    assert explainer.threshold == pytest.approx(0.1199)


def test_lime_settings_unchanged():
    assert (LIME_SEED, LIME_KERNEL_WIDTH, LIME_NUM_FEATURES, LIME_NUM_SAMPLES) == (42, 2.0, 30, 5000)


def test_validation_accepts_defaults_and_rejects_bad_input():
    values = default_values()
    row, errors = validate_row(values)
    assert errors == [] and list(row.columns) == load_schema()["feature_order"]

    bad = {**values, "number_inpatient": 999, "num_medications": 2.5,
           "admission_type_id": "99", "gender": ""}
    row, errors = validate_row(bad)
    assert row is None and len(errors) == 4


def test_model_reproduces_saved_test_auc(explainer, test_rows):
    from sklearn.metrics import roc_auc_score
    saved = json.loads((ROOT / "experiments" / "test_results.json").read_text())
    p = predict_proba(explainer.art, test_rows)
    assert p.between(0, 1).all()
    assert roc_auc_score(test_rows["target"], p) == pytest.approx(saved["test_roc_auc"], abs=1e-4)


def test_explanations(explainer):
    row, _ = validate_row(default_values())
    res = explainer.explain(row, num_samples=1000)
    assert math.isclose(res["proba"], res["lime"]["model_pred"], abs_tol=1e-9)
    assert res["shap"]["abs_error"] < 1e-6
    assert set(res["shap"]["values"]) == set(load_schema()["feature_order"])
    assert 0 <= res["agreement"]["topk_agreement"] <= 1


def test_app_renders():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=180).run()
    assert not at.exception
    at.button[0].click().run()          # submit the form with default values
    assert not at.exception
    assert not at.error
    assert any("Prediction" in h.value for h in at.header)
