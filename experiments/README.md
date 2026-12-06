# Experiment records

| File | Written by | Contents |
| --- | --- | --- |
| `results.csv` | `src/train.py` (A) | One row per model / hyperparameter run: model, parameters, CV ROC-AUC, time |
| `explanation_eval.csv` | `scripts/evaluate_explanations.py` (B) | One row per evaluated test observation (30 rows) |
| `explanation_eval_summary.csv` | same | Mean, median, min, max of LIME fidelity, SHAP error, top-3 and directional agreement |
| `lime_seed_stability.csv` | same | Top LIME features for one observation under seeds 0–4 |

Commit these files: they are the experiment records the brief asks for.
