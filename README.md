# Explainable 30-Day Readmission Predictor

Introduction to Machine Learning, Project 2: Building and Deploying an Explainable ML Application.

A Streamlit app that takes one diabetic patient's hospital-stay details, predicts the probability of
readmission within 30 days with a tuned LightGBM model, and explains the prediction with **LIME** and
**SHAP**, including their diagnostics and how far the two methods agree.

- **Live app:** _add the Streamlit Community Cloud link here_
- **Dataset:** [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI), about 101,766 stays
- **Target:** 1 = readmitted within 30 days (`readmitted == "<30"`), 0 = otherwise
- **Final model:** LightGBM, test ROC-AUC 0.6541, PR-AUC 0.1911, decision threshold 0.1199
  (full results in `experiments/test_results.json`)

## Repository layout

```
app.py                          Streamlit app (loads saved artifacts, never trains)
src/
  train.py                      data cleaning, baselines, tuning, final model, artifact export (A)
  predict.py                    predict_proba(df): standalone prediction helper (A)
  explain.py                    LIME, SHAP, diagnostics, agreement, plain-language text (B)
  model_io.py                   loads the artifacts for the app and the evaluation
  validate.py                   input validation for one observation, against schema.json
  labels.py                     readable feature names and ID meanings, display only
scripts/
  evaluate_explanations.py      30-patient evaluation, representative cases, LIME seed stability (B)
artifacts/
  model.joblib                  full pipeline: "prep" (imputation + encoding) -> "model" (LightGBM); takes the 30 cleaned features
  schema.json                   feature order, type, allowed values or range, default, and the threshold
  background.joblib             100 encoded training rows (SHAP background)
  lime_train.joblib             1,000 encoded training rows (LIME reference data)
  category_mappings.json        the code the encoder gives each category
  test.csv                      raw held-out test set, true answer in the `target` column
experiments/
  results.csv                   every model and setting tried, with its CV ROC-AUC (A)
  test_results.json             final settings, threshold and test scores (A)
  explainability/               evaluation results, graphs and the explainability report (B)
notebooks/01_eda_and_cleaning.ipynb   EDA and cleaning decisions (A)
tests/test_smoke.py             CI smoke tests
data/                           raw data (not committed; see data/README.md)
```

## Setup

Python 3.12 is recommended (CI and deployment use it).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
```

## Run the app

```bash
streamlit run app.py
```

## Reproducing the model

1. Download the dataset from the UCI Machine Learning Repository (link above). Unzip it and put
   `diabetic_data.csv` in the `data/` folder. The data folder is not uploaded to GitHub.
2. Install the pinned libraries (see Setup).
3. Run the training script from the repo root (takes about 15 minutes):
   ```bash
   python -m src.train
   ```

Running it reproduces the pushed model exactly: test ROC-AUC 0.6541, threshold 0.1199.

What `src/train.py` does:

- Cleans the data: one stay per patient, removes death and hospice discharges, groups ICD-9 codes
  into 9 families, drops drugs used by under 2% of patients.
- Splits off a 20% stratified test set before anything else.
- Runs a Logistic Regression baseline with 5-fold CV.
- Tunes LightGBM (15 settings) and Random Forest (10 settings) with `RandomizedSearchCV`.
- Picks the final model by CV score, never by test score.
- Chooses the decision threshold on out-of-fold training predictions only.
- Tests the final model once on the test set and saves everything listed under `artifacts/`,
  plus `experiments/results.csv` and `experiments/test_results.json`.

## Reproducing the explanation evaluation

```bash
python -m scripts.evaluate_explanations --output-dir experiments/reproduced
```

This re-runs the 30-patient evaluation (patients sampled with seed 42), the representative cases and
the LIME seed-stability check, and writes them to the output folder. The results match the committed
files in `experiments/explainability/`. Note: `shared_features` lists the same features but may list
them in a different order between runs.

## How it works

- **No leakage:** cleaning in `src/train.py` runs before the split. Most of it applies fixed rules
  that learn nothing from the data (one stay per patient, removing death and hospice discharges,
  grouping diagnoses). The one exception is dropping drugs that over 98% of patients never took:
  that share is counted on the whole dataset. It never looks at the target, so its effect is
  negligible. The test set is then split off, and imputation and encoding live inside the sklearn
  pipeline, so they are fitted on training data only. Keeping one stay per patient means no patient
  appears in both training and test data.
- **Encoding:** categories are ordinal-encoded (not one-hot), so each LIME and SHAP feature is exactly
  one input field of the app.
- **Same output for both methods:** LIME and SHAP both explain the model's probability of readmission
  within 30 days. SHAP uses `TreeExplainer(model_output="probability")` with the 100-row background
  sample, so its baseline and values are on the probability scale.
- **LIME settings:** seed 42, kernel width 2.0, all 30 features, 5,000 perturbation samples
  (chosen and justified in `experiments/explainability/explainability_report.md`).
- **Diagnostics shown per prediction:**
  - LIME: local fidelity (weighted R²), the black-box prediction, and the surrogate's prediction
  - SHAP: baseline (expected value), reconstructed output (baseline + sum of SHAP values), absolute
    reconstruction error
  - Agreement: top-3 agreement = (features in both top-3 lists) / 3, and directional agreement =
    share of those shared features that both methods push in the same direction
- **Predicted class:** "readmitted" when the probability is at least the threshold 0.1199, not 0.5,
  because only about 9% of patients are readmitted within 30 days.
- **Input validation:** every field is checked against `artifacts/schema.json` (allowed values,
  whole numbers within range). ID fields are sent to the model as text (`"1"`, not `1`); the app
  shows their meaning from the dataset's `IDS_mapping.csv`.
- **Deployment:** the app loads the artifacts once with `st.cache_resource` and never retrains.

## Deployment (Streamlit Community Cloud)

New app → this repository → branch `main` → main file `app.py` → Advanced settings → Python 3.12.

## CI

`.github/workflows/ci.yml` installs the pinned dependencies and runs `tests/test_smoke.py` on every
push. It checks that:

- the artifacts load and match the schema
- the LIME settings are unchanged
- validation rejects bad input
- the model reproduces the saved test ROC-AUC
- SHAP reconstructs the model output
- the app renders and handles a submitted form

## Team

| Member | Responsibility |
| --- | --- |
| Raviha Ahmed (A) | Data, preprocessing, models, tuning (`src/train.py`, `src/predict.py`, notebook) |
| Hamna Hammad (B) | Explainability and evaluation (`src/explain.py`, `scripts/evaluate_explanations.py`, `experiments/explainability/`) |
| Hafsa Tanveer (C) | App, integration, deployment, CI, README (`app.py`, `src/model_io.py`, `src/validate.py`, `src/labels.py`, `.github/`) |
