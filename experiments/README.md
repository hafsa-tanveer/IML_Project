# Experiment records

| File or folder | Written by | Contents |
| --- | --- | --- |
| `results.csv` | `src/train.py` (A) | Every model and hyperparameter setting tried, with its CV ROC-AUC |
| `test_results.json` | `src/train.py` (A) | Final model settings, threshold and held-out test scores |
| `explainability/` | `scripts/evaluate_explanations.py` and B's analysis | 30-patient evaluation, summary statistics, representative cases, LIME seed stability, graphs and `explainability_report.md` |

To re-run the explanation evaluation into a separate folder (so the committed results are not
overwritten): `python -m scripts.evaluate_explanations --output-dir experiments/reproduced`.
