"""Local LIME and SHAP explanations for the final readmission model.

Both methods explain the probability of readmission within 30 days
(class 1), using the same 30 original features.

The public explanation dictionary remains compatible with app.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer


ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"

LIME_SEED = 42
LIME_KERNEL_WIDTH = 2.0
LIME_NUM_FEATURES = 30
LIME_NUM_SAMPLES = 5000

SCALE = "probability of readmission within 30 days (0 to 1)"

LIMITATIONS = (
    "These explanations describe the model's behavior, not the "
    "real-world causes of readmission. They are not medical advice. "
    "The predicted probability is a model estimate, not a guaranteed "
    "outcome or a clinically validated individual risk estimate. "
    "LIME uses a local linear approximation fitted to randomly "
    "generated observations, which may not represent realistic "
    "patient combinations. Low local fidelity limits confidence "
    "in this approximation. Results may change with the random "
    "seed, and stability does not guarantee fidelity. "
    "SHAP contributions depend on the trained model and the "
    "selected 100-row training background. Accurate SHAP "
    "reconstruction does not establish clinical validity. "
    "LIME and SHAP use different reference interpretations, "
    "so their contribution magnitudes are not directly equivalent. "
    "Directional agreement concerns only comparable shared "
    "top-ranked features, not the entire explanation. "
    "Neither method establishes causality."
)


class Explainer:
    """Build once and reuse for individual patient explanations."""

    def __init__(self, art):
        self.art = art

        with open(ARTIFACTS / "schema.json", encoding="utf-8") as f:
            self.schema = json.load(f)

        with open(
            ARTIFACTS / "category_mappings.json",
            encoding="utf-8"
        ) as f:
            mappings = json.load(f)

        self.features = list(self.schema["feature_order"])
        self.threshold = float(self.schema["threshold"])

        if len(self.features) != LIME_NUM_FEATURES:
            raise ValueError("Unexpected number of model features.")

        if list(art.background.columns) != self.features:
            raise ValueError("SHAP background feature order mismatch.")

        if list(art.lime_train.columns) != self.features:
            raise ValueError("LIME reference feature order mismatch.")

        if list(art.model.classes_) != [0, 1]:
            raise ValueError("Unexpected model class order.")

        specs = {
            f["name"]: f for f in self.schema["features"]
        }

        self.cat_idx = [
            i for i, name in enumerate(self.features)
            if specs[name]["type"] == "category"
        ]

        # Decode actual encoder codes, not schema-list positions.
        self.cat_names = {}

        for i in self.cat_idx:
            name = self.features[i]
            groups = {}

            for label, code in mappings[name].items():
                groups.setdefault(int(code), []).append(str(label))

            codes = sorted(groups)

            if codes != list(range(len(codes))):
                raise ValueError(
                    f"Unexpected category codes for {name}"
                )

            self.cat_names[i] = [
                groups[code][0]
                if len(groups[code]) == 1
                else "Infrequent / grouped categories"
                for code in codes
            ]

        self.lime_data = art.lime_train[
            self.features
        ].to_numpy()

        self.shap_explainer = shap.TreeExplainer(
            art.model,
            data=art.background,
            model_output="probability",
            feature_perturbation="interventional"
        )

    def encode(self, raw_row: pd.DataFrame) -> pd.DataFrame:
        """Use the fitted preprocessing step without retraining."""

        if len(raw_row) != 1:
            raise ValueError("Exactly one patient row is required.")

        encoded = self.art.prep.transform(
            raw_row[self.features]
        )

        if isinstance(encoded, pd.DataFrame):
            encoded = encoded[self.features].to_numpy()

        encoded = pd.DataFrame(
            encoded,
            columns=self.features,
            index=raw_row.index
        )

        if not np.isfinite(encoded.to_numpy(dtype=float)).all():
            raise ValueError("Non-finite encoded feature values.")

        for i in self.cat_idx:
            value = float(encoded.iloc[0, i])

            if (
                not value.is_integer()
                or value < 0
                or value >= len(self.cat_names[i])
            ):
                raise ValueError(
                    f"Unsupported category for {self.features[i]}"
                )

        return encoded

    def _predict_fn(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities from already encoded observations."""

        X_df = pd.DataFrame(X, columns=self.features)
        return self.art.model.predict_proba(X_df)

    def lime_explainer(
        self, seed: int = LIME_SEED
    ) -> LimeTabularExplainer:

        return LimeTabularExplainer(
            training_data=self.lime_data,
            feature_names=self.features,
            class_names=["No Readmission", "Readmission"],
            categorical_features=self.cat_idx,
            categorical_names=self.cat_names,
            mode="classification",
            discretize_continuous=True,
            kernel_width=LIME_KERNEL_WIDTH,
            random_state=seed
        )

    def lime(
        self,
        enc_row: pd.DataFrame,
        seed: int = LIME_SEED,
        num_samples: int = LIME_NUM_SAMPLES
    ) -> dict:

        exp = self.lime_explainer(seed).explain_instance(
            enc_row.to_numpy()[0],
            self._predict_fn,
            labels=(1,),
            num_features=LIME_NUM_FEATURES,
            num_samples=num_samples
        )

        idx_weights = exp.as_map()[1]
        rules = [rule for rule, _ in exp.as_list(label=1)]

        model_pred = float(exp.predict_proba[1])
        local_pred = float(np.ravel(exp.local_pred)[0])

        return {
            "weights": {
                self.features[i]: float(w)
                for i, w in idx_weights
            },
            "rules": {
                self.features[i]: rule
                for (i, _), rule in zip(idx_weights, rules)
            },
            "fidelity_r2": float(exp.score),
            "local_pred": local_pred,
            "model_pred": model_pred,
            "intercept": float(exp.intercept[1]),
            "signed_error": local_pred - model_pred,
            "absolute_error": abs(local_pred - model_pred),
            "seed": int(seed),
            "num_samples": int(num_samples)
        }

    def shap(self, enc_row: pd.DataFrame) -> dict:

        values = np.asarray(
            self.shap_explainer.shap_values(enc_row)
        )

        # Handle alternative binary-class SHAP output formats.
        if values.shape == (1, len(self.features), 2):
            values = values[..., 1]

        elif values.shape == (2, 1, len(self.features)):
            values = values[1]

        if values.shape != (1, len(self.features)):
            raise ValueError(
                f"Unexpected SHAP output shape: {values.shape}"
            )

        values = values.reshape(-1)

        base = float(
            np.ravel(self.shap_explainer.expected_value)[-1]
        )

        model_out = float(
            self.art.model.predict_proba(enc_row)[0, 1]
        )

        reconstructed = base + float(values.sum())

        return {
            "values": {
                f: float(v)
                for f, v in zip(self.features, values)
            },
            "base_value": base,
            "reconstructed": reconstructed,
            "model_output": model_out,
            "abs_error": abs(reconstructed - model_out),
            "shap_sum": float(values.sum()),
            "scale": SCALE
        }

    @staticmethod
    def agreement(lime_w: dict, shap_v: dict, k: int = 3) -> dict:

        if k < 1:
            raise ValueError("k must be positive.")

        lime_top = sorted(
            lime_w, key=lambda f: abs(lime_w[f]), reverse=True
        )[:k]

        shap_top = sorted(
            shap_v, key=lambda f: abs(shap_v[f]), reverse=True
        )[:k]

        shared = [f for f in lime_top if f in shap_top]

        matches = {
            f: bool(np.sign(lime_w[f]) == np.sign(shap_v[f]))
            for f in shared
            if lime_w[f] != 0 and shap_v[f] != 0
        }

        return {
            "lime_top": lime_top,
            "shap_top": shap_top,
            "shared": shared,
            "topk_agreement": len(shared) / k,
            "direction_matches": matches,
            "directional_agreement": (
                sum(matches.values()) / len(matches)
                if matches else None
            ),
            "shared_feature_count": len(shared),
            "direction_comparison_count": len(matches)
        }

    def explain(
        self,
        raw_row: pd.DataFrame,
        seed: int = LIME_SEED,
        num_samples: int = LIME_NUM_SAMPLES
    ) -> dict:

        enc = self.encode(raw_row)

        lime_res = self.lime(
            enc, seed=seed, num_samples=num_samples
        )

        shap_res = self.shap(enc)

        proba = float(
            self.art.pipeline.predict_proba(
                raw_row[self.features]
            )[0, 1]
        )

        if not np.isclose(
            proba, shap_res["model_output"],
            atol=1e-9, rtol=0
        ):
            raise ValueError(
                "Raw and encoded predictions do not match."
            )

        return {
            "proba": proba,
            "no_readmission_probability": 1.0 - proba,
            "predicted_class": int(proba >= self.threshold),
            "threshold": self.threshold,
            "lime": lime_res,
            "shap": shap_res,
            "agreement": self.agreement(
                lime_res["weights"],
                shap_res["values"]
            )
        }


def plain_language(result: dict, raw_row: pd.DataFrame) -> str:
    """Explain model behavior in accessible, noncausal language."""

    labels = {
        "number_inpatient": "previous inpatient visits",
        "number_emergency": "previous emergency visits",
        "number_outpatient": "previous outpatient visits",
        "time_in_hospital": "length of hospital stay",
        "num_medications": "number of medications",
        "num_lab_procedures": "number of laboratory procedures",
        "num_procedures": "number of procedures",
        "number_diagnoses": "number of diagnoses",
        "discharge_disposition_id": "discharge disposition code",
        "admission_type_id": "admission type code",
        "admission_source_id": "admission source code",
        "diag_1": "primary diagnosis group",
        "diag_2": "secondary diagnosis group",
        "diag_3": "additional diagnosis group",
        "diabetesMed": "diabetes medication use",
        "payer_code": "insurance payer code",
        "medical_specialty": "medical specialty",
        "max_glu_serum": "serum glucose result",
        "A1Cresult": "A1C test result",
        "change": "diabetes medication change"
    }

    def describe(feature):
        label = labels.get(
            feature, feature.replace("_", " ")
        )

        value = raw_row.iloc[0][feature]

        if feature == "time_in_hospital":
            value = f"{value} days"

        elif feature == "age":
            value = str(value)

            if value.startswith("[") and value.endswith(")"):
                bounds = value[1:-1].split("-")

                if len(bounds) == 2:
                    value = (
                        f"{bounds[0]} to under "
                        f"{bounds[1]} years"
                    )

        return f"{label} ({value})"

    proba = result["proba"]
    threshold = result["threshold"]

    pct = 100 * proba
    threshold_pct = 100 * threshold
    base_pct = 100 * result["shap"]["base_value"]

    if result["predicted_class"] == 1:
        classification = "readmission within 30 days"
        comparison = "at or above"
    else:
        classification = "no readmission within 30 days"
        comparison = "below"

    text = (
        f"The model estimates a **{pct:.2f}%** probability "
        f"of readmission within 30 days. "
        f"Its predicted class is **{classification}**, "
        f"because the estimated probability is {comparison} "
        f"the decision threshold of {threshold_pct:.2f}%. "
        "This classification is not a guarantee of the "
        "patient's actual outcome. "
    )

    text += (
        f"The average model prediction for the SHAP "
        f"reference group is approximately {base_pct:.2f}%. "
    )

    sv = result["shap"]["values"]

    up = sorted(
        (f for f in sv if sv[f] > 0),
        key=lambda f: -sv[f]
    )[:2]

    down = sorted(
        (f for f in sv if sv[f] < 0),
        key=lambda f: sv[f]
    )[:2]

    if up:
        text += (
            "According to SHAP, the details contributing "
            "most toward a higher model estimate were "
            + " and ".join(map(describe, up)) + ". "
        )

    if down:
        text += (
            "The details contributing most toward a lower "
            "model estimate were "
            + " and ".join(map(describe, down)) + ". "
        )

    lime = result["lime"]

    lime_pct = 100 * lime["local_pred"]
    error_pp = 100 * abs(lime["local_pred"] - proba)
    fidelity = lime["fidelity_r2"]

    text += (
        f"LIME's simplified local approximation gives "
        f"a probability estimate of {lime_pct:.2f}%, "
        f"which differs from the actual model prediction "
        f"by {error_pp:.2f} percentage points. "
        f"Its local fidelity score is {fidelity:.2f}, "
        "where 1 represents a perfect local fit. "
        "This score measures how closely the simplified "
        "explanation approximates the model near this "
        "patient, not how accurately the model predicts "
        "actual readmission outcomes. "
    )

    if fidelity < 0.5:
        text += (
            "The limited local fit means that LIME's "
            "feature explanation should be treated "
            "with particular caution. "
        )
    else:
        text += (
            "The local approximation is still imperfect "
            "and should not be treated as an exact "
            "description of the model. "
        )

    lime_class = int(lime["local_pred"] >= threshold)

    if lime_class != result["predicted_class"]:
        text += (
            "The LIME approximation falls on the opposite "
            "side of the decision threshold from the "
            "actual model prediction. The reported "
            "classification uses the actual model, "
            "not the LIME approximation. "
        )

    agree = result["agreement"]
    shared = len(agree["shared"])

    text += (
        f"LIME and SHAP share {shared} of their "
        "three highest-ranked features. "
    )

    if shared == 0:
        text += (
            "The methods identify different leading "
            "features, so directional agreement "
            "cannot be calculated. "
        )

    elif agree["directional_agreement"] is None:
        text += (
            "Directional agreement is undefined because "
            "there are no comparable nonzero shared "
            "contributions. "
        )

    elif agree["directional_agreement"] == 1.0:
        text += (
            "The comparable shared features contribute "
            "in the same direction, but this does not "
            "mean the complete explanations agree. "
        )

    else:
        text += (
            "The methods differ in direction for at "
            "least one comparable shared feature. "
        )

    text += (
        "These explanations describe model behavior, "
        "not the causes of readmission. They are not "
        "medical advice."
    )

    return text
