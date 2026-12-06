"""Evaluate the explanation pipeline on 30 random held-out test rows, plus the LIME seed-stability check.

Owner: B. Uses artifacts/test_sample.csv, which A's save_artifacts() writes from the TEST split.
Outputs (in experiments/):
  explanation_eval.csv          one row per observation
  explanation_eval_summary.csv  mean / median / min / max of each metric
  lime_seed_stability.csv       top features per seed for one observation

Run from the repo root:  python -m scripts.evaluate_explanations
"""
from __future__ import annotations

import pandas as pd

from src import config
from src.explain import Explainer
from src.features import feature_names
from src.model_io import load_artifacts

N_ROWS = 30          # confirmed by the instructor
SEEDS = [0, 1, 2, 3, 4]


def main() -> None:
    explainer = Explainer(load_artifacts())
    test = pd.read_csv(config.TEST_SAMPLE_PATH)
    sample = test.sample(N_ROWS, random_state=config.RANDOM_STATE).reset_index(drop=True)

    records = []
    for i, row in sample.iterrows():
        raw = row[feature_names()].to_frame().T.infer_objects()
        res = explainer.explain(raw, seed=0)
        ag = res["agreement"]
        records.append({
            "row": i,
            "label": int(row["label"]),
            "proba": res["proba"],
            "lime_fidelity_r2": res["lime"]["fidelity_r2"],
            "lime_local_pred": res["lime"]["local_pred"],
            "shap_base": res["shap"]["base_value"],
            "shap_abs_error": res["shap"]["abs_error"],
            "top3_agreement": ag["topk_agreement"],
            "directional_agreement": ag["directional_agreement"],
            "lime_top3": "|".join(ag["lime_top"]),
            "shap_top3": "|".join(ag["shap_top"]),
        })
    df = pd.DataFrame(records)
    config.EXPERIMENTS.mkdir(exist_ok=True)
    df.to_csv(config.EXPERIMENTS / "explanation_eval.csv", index=False)

    metrics = ["lime_fidelity_r2", "shap_abs_error", "top3_agreement", "directional_agreement"]
    summary = df[metrics].agg(["mean", "median", "min", "max", "count"]).T
    summary.to_csv(config.EXPERIMENTS / "explanation_eval_summary.csv")
    print(summary.round(4))

    # Candidates for the three case studies (B picks the final ones and investigates why).
    print("\nHigh fidelity + full agreement:",
          df.query("top3_agreement == 1").nlargest(3, "lime_fidelity_r2")["row"].tolist())
    print("Lowest fidelity:", df.nsmallest(3, "lime_fidelity_r2")["row"].tolist())
    print("Strongest disagreement:", df.nsmallest(3, "top3_agreement")["row"].tolist())

    # Seed stability on one observation.
    raw = sample.loc[[0], feature_names()]
    rows = []
    for s in SEEDS:
        lime = explainer.lime(explainer.encode(raw), seed=s)
        top = sorted(lime["weights"], key=lambda f: abs(lime["weights"][f]), reverse=True)[:5]
        rows.append({"seed": s, "fidelity_r2": lime["fidelity_r2"], **{f"top{k+1}": f for k, f in enumerate(top)}})
    stab = pd.DataFrame(rows)
    stab.to_csv(config.EXPERIMENTS / "lime_seed_stability.csv", index=False)
    print("\nLIME seed stability (row 0):\n", stab.to_string(index=False))


if __name__ == "__main__":
    main()
