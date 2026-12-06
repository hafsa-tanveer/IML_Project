"""LIME + SHAP explanations, their diagnostics, and agreement between them.

Owner: B. This is a working first version so the app (C) can be built now.
B: review, test and extend it (the 30-row evaluation lives in
scripts/evaluate_explanations.py). Keep the shape of the dict returned by
Explainer.explain() stable, because app.py reads those keys.

Both methods explain the SAME output: the model's probability of
readmission within 30 days (class 1), in the SAME feature space: the
ordinal-encoded columns, which are 1:1 with the original inputs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer

from src.features import feature_specs
from src.model_io import Artifacts

SCALE = "probability of readmission within 30 days (0 to 1)"

LIMITATIONS = (
    "These explanations describe how this model behaves for this one patient. They do not show "
    "what causes readmission in real life, and they are not medical advice. LIME fits a simple "
    "model on randomly generated look-alike patients, so its answer can change slightly between "
    "runs and is only as reliable as its fidelity score. SHAP compares this patient with a small "
    "sample of training patients, so its numbers depend on that sample. When the two methods "
    "disagree, treat the explanation with extra caution."
)


class Explainer:
    """Build once (expensive), then call explain() per observation (cheap)."""

    def __init__(self, art: Artifacts):
        self.art = art
        self.features: list[str] = list(art.background.columns)  # encoded order the model expects
        specs = {f["name"]: f for f in feature_specs()}
        self.cat_idx = [i for i, f in enumerate(self.features) if specs[f]["type"] == "categorical"]
        self.cat_names = {i: specs[self.features[i]]["categories"] for i in self.cat_idx}
        self.shap_explainer = shap.TreeExplainer(
            art.model, data=art.background, model_output="probability",
            feature_perturbation="interventional",
        )

    # -- helpers --------------------------------------------------------------
    def encode(self, raw_row: pd.DataFrame) -> pd.DataFrame:
        return self.art.prep.transform(raw_row)[self.features]

    def _predict_fn(self, X: np.ndarray) -> np.ndarray:
        return self.art.model.predict_proba(pd.DataFrame(X, columns=self.features))

    def lime_explainer(self, seed: int) -> LimeTabularExplainer:
        return LimeTabularExplainer(
            self.art.lime_train[self.features].to_numpy(),
            feature_names=self.features, class_names=["Not readmitted", "Readmitted <30d"],
            categorical_features=self.cat_idx, categorical_names=self.cat_names,
            mode="classification", discretize_continuous=True, random_state=seed,
        )

    # -- the two methods ---------------------------------------------------------
    def lime(self, enc_row: pd.DataFrame, seed: int = 0, num_samples: int = 5000) -> dict:
        exp = self.lime_explainer(seed).explain_instance(
            enc_row.to_numpy()[0], self._predict_fn, labels=(1,),
            num_features=len(self.features), num_samples=num_samples,
        )
        idx_weights = exp.as_map()[1]
        rules = [r for r, _ in exp.as_list(label=1)]
        return {
            "weights": {self.features[i]: float(w) for i, w in idx_weights},
            "rules": {self.features[i]: rule for (i, _), rule in zip(idx_weights, rules)},
            "fidelity_r2": float(exp.score),          # weighted R^2 of LIME's local surrogate
            "local_pred": float(np.ravel(exp.local_pred)[0]),  # surrogate's prediction here
            "model_pred": float(exp.predict_proba[1]),          # black-box prediction here
            "intercept": float(exp.intercept[1]),
        }

    def shap(self, enc_row: pd.DataFrame) -> dict:
        values = np.asarray(self.shap_explainer.shap_values(enc_row))
        if values.ndim == 3:                       # (rows, features, classes) in some versions
            values = values[..., 1]
        values = values.reshape(-1)
        base = np.ravel(self.shap_explainer.expected_value)
        base = float(base[-1])                     # positive class if two are returned
        model_out = float(self.art.model.predict_proba(enc_row)[0, 1])
        reconstructed = base + float(values.sum())
        return {
            "values": {f: float(v) for f, v in zip(self.features, values)},
            "base_value": base,
            "reconstructed": reconstructed,
            "model_output": model_out,
            "abs_error": abs(reconstructed - model_out),
            "scale": SCALE,
        }

    # -- agreement -----------------------------------------------------------------
    @staticmethod
    def agreement(lime_w: dict, shap_v: dict, k: int = 3) -> dict:
        lime_top = sorted(lime_w, key=lambda f: abs(lime_w[f]), reverse=True)[:k]
        shap_top = sorted(shap_v, key=lambda f: abs(shap_v[f]), reverse=True)[:k]
        shared = [f for f in lime_top if f in shap_top]
        matches = {f: bool(np.sign(lime_w[f]) == np.sign(shap_v[f])) for f in shared}
        return {
            "lime_top": lime_top,
            "shap_top": shap_top,
            "shared": shared,
            "topk_agreement": len(shared) / k,           # brief: shared / 3
            "direction_matches": matches,
            # Share of shared features pushing the same way; None if nothing is shared.
            "directional_agreement": (sum(matches.values()) / len(shared)) if shared else None,
        }

    # -- everything the app shows ---------------------------------------------------
    def explain(self, raw_row: pd.DataFrame, seed: int = 0, num_samples: int = 5000) -> dict:
        enc = self.encode(raw_row)
        lime_res = self.lime(enc, seed=seed, num_samples=num_samples)
        shap_res = self.shap(enc)
        proba = shap_res["model_output"]
        return {
            "proba": proba,
            "predicted_class": int(proba >= self.art.threshold),
            "threshold": self.art.threshold,
            "lime": lime_res,
            "shap": shap_res,
            "agreement": self.agreement(lime_res["weights"], shap_res["values"]),
        }


def plain_language(result: dict, raw_row: pd.DataFrame) -> str:
    """Short explanation for a non-technical reader, built from the SHAP values.

    B: rewrite the wording as you like; keep it short and free of jargon.
    """
    labels = {f["name"]: f.get("label", f["name"]) for f in feature_specs()}
    sv = result["shap"]["values"]
    up = sorted((f for f in sv if sv[f] > 0), key=lambda f: -sv[f])[:2]
    down = sorted((f for f in sv if sv[f] < 0), key=lambda f: sv[f])[:2]

    def describe(f):
        return f"{labels[f].lower()} ({raw_row.iloc[0][f]})"

    pct = round(100 * result["proba"])
    base_pct = round(100 * result["shap"]["base_value"])
    text = (f"The model estimates a **{pct}%** chance that this patient is readmitted within "
            f"30 days, compared with about {base_pct}% for a typical patient in the data. ")
    if up:
        text += "The details that raised the estimate most were " + " and ".join(map(describe, up)) + ". "
    if down:
        text += "The details that lowered it most were " + " and ".join(map(describe, down)) + ". "
    agree = result["agreement"]
    if agree["topk_agreement"] >= 2 / 3:
        text += "Both explanation methods broadly agree on the most important details."
    else:
        text += ("The two explanation methods disagree on which details matter most, "
                 "so read this explanation with caution.")
    return text
