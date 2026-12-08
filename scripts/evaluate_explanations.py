"""Reproduce the final held-out explainability evaluation.

Owner: B — Explainability

Run from the repository root:
    python -m scripts.evaluate_explanations

Optional separate output directory:
    python -m scripts.evaluate_explanations --output-dir experiments/reproduced

The evaluation uses 30 held-out patients selected without replacement
using NumPy's random generator with seed 42.

LIME uses the validated settings from src/explain.py.
SHAP explains the positive-class probability.

Undefined directional agreement is saved as a missing CSV value.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.explain import (
    Explainer,
    LIME_SEED,
    LIME_NUM_SAMPLES,
    LIMITATIONS,
    plain_language
)
from src.model_io import Artifacts


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"

N_ROWS = 30
SAMPLE_SEED = 42
SEEDS = [0, 1, 2, 3, 4]

METRICS = [
    "model_probability",
    "lime_local_prediction",
    "lime_fidelity",
    "lime_signed_error",
    "lime_absolute_error",
    "shap_baseline",
    "shap_reconstructed",
    "shap_reconstruction_error",
    "top3_agreement",
    "directional_agreement",
    "shared_feature_count"
]


def load_final_artifacts():
    """Load the final model without the legacy metadata dependency."""

    with open(
        ARTIFACTS / "schema.json",
        encoding="utf-8"
    ) as f:
        schema = json.load(f)

    art = Artifacts(
        pipeline=joblib.load(
            ARTIFACTS / "model.joblib"
        ),
        background=joblib.load(
            ARTIFACTS / "background.joblib"
        ),
        lime_train=joblib.load(
            ARTIFACTS / "lime_train.joblib"
        ),
        metadata=schema
    )

    return art, schema


def load_test_data(schema):
    """Preserve categorical IDs and literal None categories."""

    category_dtypes = {
        f["name"]: str
        for f in schema["features"]
        if f["type"] == "category"
    }

    test = pd.read_csv(
        ARTIFACTS / "test.csv",
        dtype=category_dtypes,
        keep_default_na=False
    )

    expected = schema["feature_order"] + ["target"]

    if list(test.columns) != expected:
        raise ValueError("Unexpected test CSV structure.")

    if not test["target"].isin([0, 1]).all():
        raise ValueError("Unexpected target values.")

    return test


def evaluation_record(idx, target, result):
    """Convert an explanation into a patient-level record."""

    lime = result["lime"]
    shap = result["shap"]
    ag = result["agreement"]

    return {
        "patient_index": int(idx),
        "actual_target": int(target),
        "predicted_class": result["predicted_class"],
        "threshold": result["threshold"],
        "model_probability": result["proba"],
        "no_readmission_probability": (
            result["no_readmission_probability"]
        ),
        "lime_local_prediction": lime["local_pred"],
        "lime_fidelity": lime["fidelity_r2"],
        "lime_signed_error": lime["signed_error"],
        "lime_absolute_error": lime["absolute_error"],
        "shap_baseline": shap["base_value"],
        "shap_sum": shap["shap_sum"],
        "shap_reconstructed": shap["reconstructed"],
        "shap_reconstruction_error": shap["abs_error"],
        "top3_agreement": ag["topk_agreement"],
        "directional_agreement": ag["directional_agreement"],
        "direction_matches": sum(
            ag["direction_matches"].values()
        ),
        "shared_feature_count": len(ag["shared"]),
        "lime_top3": ", ".join(ag["lime_top"]),
        "shap_top3": ", ".join(ag["shap_top"]),
        "shared_features": ", ".join(ag["shared"]),
        "seed": LIME_SEED
    }


def select_cases(df):
    """Select three distinct cases using observed explanation behavior."""

    high = df.sort_values(
        ["top3_agreement", "lime_fidelity"],
        ascending=[False, False]
    ).iloc[0]

    remaining = df[
        df["patient_index"] != high["patient_index"]
    ]

    # Isolate low fidelity from complete top-3 disagreement.
    low_candidates = remaining[
        remaining["top3_agreement"] > 0
    ]

    if low_candidates.empty:
        low_candidates = remaining

    low = low_candidates.sort_values(
        "lime_fidelity"
    ).iloc[0]

    remaining = remaining[
        remaining["patient_index"] != low["patient_index"]
    ]

    disagreement = remaining.sort_values(
        ["top3_agreement", "lime_absolute_error"],
        ascending=[True, False]
    ).iloc[0]

    return {
        "high_fidelity_agreement": int(
            high["patient_index"]
        ),
        "low_fidelity": int(low["patient_index"]),
        "substantial_disagreement": int(
            disagreement["patient_index"]
        )
    }


def mean_pairwise_overlap(rankings, k):
    """Mean shared-feature fraction across all seed pairs."""

    overlaps = [
        len(set(a) & set(b)) / k
        for a, b in combinations(rankings, 2)
    ]

    return float(np.mean(overlaps))


def main():
    parser = argparse.ArgumentParser(
        description="Reproduce final explanation evaluation."
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "experiments/reproduced"
    )

    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    art, schema = load_final_artifacts()
    explainer = Explainer(art)

    test = load_test_data(schema)
    features = schema["feature_order"]

    indices = np.random.default_rng(
        SAMPLE_SEED
    ).choice(
        len(test),
        size=N_ROWS,
        replace=False
    )

    records = []
    feature_records = []
    explanations = {}

    print("===== HELD-OUT EVALUATION =====")

    for count, idx in enumerate(indices, start=1):

        idx = int(idx)
        raw = test.iloc[[idx]][features].copy()

        result = explainer.explain(
            raw,
            seed=LIME_SEED,
            num_samples=LIME_NUM_SAMPLES
        )

        if result["shap"]["abs_error"] >= 1e-6:
            raise ValueError(
                f"SHAP reconstruction failed for patient {idx}"
            )

        explanations[idx] = result

        records.append(
            evaluation_record(
                idx,
                test.iloc[idx]["target"],
                result
            )
        )

        lime = result["lime"]
        shap = result["shap"]
        ag = result["agreement"]

        for f in features:
            lw = lime["weights"][f]
            sv = shap["values"][f]

            feature_records.append({
                "patient_index": idx,
                "feature": f,
                "lime_weight": lw,
                "shap_value": sv,
                "abs_lime_weight": abs(lw),
                "abs_shap_value": abs(sv),
                "lime_top3": int(f in ag["lime_top"]),
                "shap_top3": int(f in ag["shap_top"])
            })

        print(f"[{count:02d}/{N_ROWS}] Patient {idx}: complete")

    df = pd.DataFrame(records)

    df.to_csv(
        output / "evaluation_30_patients.csv",
        index=False
    )

    summary = df[METRICS].agg(
        ["mean", "median", "std", "min", "max", "count"]
    ).T

    summary.to_csv(
        output / "evaluation_summary.csv"
    )

    pd.DataFrame(feature_records).to_csv(
        output / "patient_feature_analysis.csv",
        index=False
    )

    print("\n===== EVALUATION SUMMARY =====")
    print(summary.to_string())

    cases = select_cases(df)

    print("\n===== REPRESENTATIVE CASES =====")
    print(cases)

    case_records = []
    case_features = []
    plain_text = []

    stability_records = []
    stability_feature_records = []
    stability_summaries = []
    feature_stability_records = []

    for case_type, idx in cases.items():

        raw = test.iloc[[idx]][features].copy()
        encoded = explainer.encode(raw)
        result = explanations[idx]

        case_records.append({
            "case_type": case_type,
            **evaluation_record(
                idx,
                test.iloc[idx]["target"],
                result
            )
        })

        plain_text.append(
            f"## {case_type} — Patient {idx}\n\n"
            + plain_language(result, raw)
        )

        for f in features:

            lw = result["lime"]["weights"][f]
            sv = result["shap"]["values"][f]

            case_features.append({
                "case_type": case_type,
                "patient_index": idx,
                "feature": f,
                "raw_value": raw.iloc[0][f],
                "encoded_value": encoded.iloc[0][f],
                "lime_rule": result["lime"]["rules"][f],
                "lime_weight": lw,
                "shap_value": sv,
                "abs_lime": abs(lw),
                "abs_shap": abs(sv)
            })

        case_seed_records = []
        case_seed_features = []

        top3_rankings = []
        top5_rankings = []

        for seed in SEEDS:

            lime = explainer.lime(
                encoded,
                seed=seed,
                num_samples=LIME_NUM_SAMPLES
            )

            ranked = sorted(
                lime["weights"],
                key=lambda f: abs(lime["weights"][f]),
                reverse=True
            )

            top3 = ranked[:3]
            top5 = ranked[:5]

            top3_rankings.append(top3)
            top5_rankings.append(top5)

            record = {
                "case_type": case_type,
                "patient_index": idx,
                "seed": seed,
                "model_probability": lime["model_pred"],
                "lime_prediction": lime["local_pred"],
                "lime_fidelity": lime["fidelity_r2"],
                "absolute_error": lime["absolute_error"],
                "top3": ", ".join(top3),
                "top5": ", ".join(top5)
            }

            stability_records.append(record)
            case_seed_records.append(record)

            for f in features:

                feature_record = {
                    "case_type": case_type,
                    "patient_index": idx,
                    "seed": seed,
                    "feature": f,
                    "lime_weight": lime["weights"][f],
                    "in_top3": int(f in top3),
                    "in_top5": int(f in top5)
                }

                stability_feature_records.append(
                    feature_record
                )

                case_seed_features.append(
                    feature_record
                )

            print(
                f"Stability: {case_type}, seed {seed}: complete"
            )

        stab = pd.DataFrame(case_seed_records)

        stability_summaries.append({
            "case_type": case_type,
            "mean_fidelity": stab["lime_fidelity"].mean(),
            "std_fidelity": stab["lime_fidelity"].std(),
            "mean_prediction": stab["lime_prediction"].mean(),
            "std_prediction": stab["lime_prediction"].std(),
            "mean_absolute_error": stab["absolute_error"].mean(),
            "mean_pairwise_top3_overlap": (
                mean_pairwise_overlap(top3_rankings, 3)
            ),
            "mean_pairwise_top5_overlap": (
                mean_pairwise_overlap(top5_rankings, 5)
            )
        })

        sf = pd.DataFrame(case_seed_features)

        for f in features:

            rows = sf[sf["feature"] == f]
            weights = rows["lime_weight"]

            top3_frequency = int(rows["in_top3"].sum())
            top5_frequency = int(rows["in_top5"].sum())

            feature_stability_records.append({
                "case_type": case_type,
                "patient_index": idx,
                "feature": f,
                "mean_weight": weights.mean(),
                "std_weight": weights.std(),
                "min_weight": weights.min(),
                "max_weight": weights.max(),
                "top3_frequency": top3_frequency,
                "top5_frequency": top5_frequency,
                "top3_percentage": (
                    100 * top3_frequency / len(SEEDS)
                ),
                "top5_percentage": (
                    100 * top5_frequency / len(SEEDS)
                ),
                "sign_changed": bool(
                    (weights < 0).any()
                    and (weights > 0).any()
                )
            })

    pd.DataFrame(case_records).to_csv(
        output / "representative_cases.csv",
        index=False
    )

    pd.DataFrame(case_features).to_csv(
        output / "representative_case_features.csv",
        index=False
    )

    pd.DataFrame(stability_records).to_csv(
        output / "lime_stability.csv",
        index=False
    )

    pd.DataFrame(stability_feature_records).to_csv(
        output / "lime_stability_feature_weights.csv",
        index=False
    )

    stability_summary = pd.DataFrame(
        stability_summaries
    ).set_index("case_type")

    stability_summary.to_csv(
        output / "lime_stability_summary.csv"
    )

    pd.DataFrame(feature_stability_records).to_csv(
        output / "lime_feature_stability_summary.csv",
        index=False
    )

    (output / "plain_language_examples.md").write_text(
        "# Representative patient explanations\n\n"
        + "\n\n".join(plain_text)
        + "\n\n## Limitations\n\n"
        + LIMITATIONS
        + "\n",
        encoding="utf-8"
    )

    print("\n===== STABILITY SUMMARY =====")
    print(stability_summary.to_string())

    print("\n===== FINAL CHECKS =====")

    assert len(df) == 30
    assert len(feature_records) == 900
    assert len(set(cases.values())) == 3
    assert len(case_features) == 90
    assert len(stability_records) == 15
    assert len(stability_feature_records) == 450
    assert len(feature_stability_records) == 90

    print("All output structure checks passed.")
    print("Results saved to:", output)


if __name__ == "__main__":
    main()
