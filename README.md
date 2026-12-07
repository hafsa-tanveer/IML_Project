# Explainable 30-Day Readmission Predictor

Introduction to Machine Learning, Project 2: Building and Deploying an Explainable ML Application.

A Streamlit app that takes one diabetic patient's hospital-stay details, predicts the probability of
readmission within 30 days, and explains the prediction with **LIME** and **SHAP**, including their
diagnostics and how far the two methods agree.

- **Live app:** _add the Streamlit Community Cloud link here_
- **Dataset:** [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (UCI), about 101,766 stays
- **Target:** 1 = readmitted within 30 days (`readmitted == "<30"`), 0 = otherwise

> **Status:** the artifacts in `artifacts/` are currently a **stand-in model trained on synthetic data**
> (see `artifacts/metadata.json`), so the app can be built and tested. They are replaced by the real
> model when `src/train.py` is run.

## Repository layout

```
app.py                         Streamlit app (loads artifacts, never trains)
src/
  config.py                    all file paths and constants
  features.py                  schema helpers, raw-data cleaning, preprocessing step
  model_io.py                  save_artifacts / load_artifacts / predict_proba
  validate.py                  input validation for one observation
  explain.py                   LIME, SHAP, diagnostics, agreement, plain-language text
  train.py                     real training, tuning and artifact export
scripts/
  make_dummy_model.py          stand-in artifacts (delete once the real model exists)
  evaluate_explanations.py     30-row explanation evaluation + LIME seed stability
artifacts/
  schema.json                  input contract: features, types, ranges, categories, defaults
  model.joblib                 Pipeline: "prep" (impute + ordinal encode) -> "model"
  background.joblib            100 encoded training rows (SHAP background)
  lime_train.joblib            1,000 encoded training rows (LIME sampling statistics)
  test_sample.csv              raw held-out rows + label (explanation evaluation)
  metadata.json                training data, model type, threshold, test metrics, library versions
experiments/                   experiment records (tuning runs, explanation evaluation)
notebooks/                     EDA and prototypes
tests/test_smoke.py            CI smoke tests
data/                          raw data (not committed; see data/README.md)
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

## Reproduce the model

1. Download the data into `data/diabetic_data.csv` (see `data/README.md`).
2. Train, tune and export artifacts:
   ```bash
   python -m src.train
   ```
3. Evaluate the explanations on 30 random test rows and run the seed-stability check:
   ```bash
   python -m scripts.evaluate_explanations
   ```
4. Run the tests, then commit `artifacts/` and `experiments/`:
   ```bash
   python -m pytest -q
   ```

Until `src/train.py` is finished, `python -m scripts.make_dummy_model` regenerates the stand-in
artifacts (on the real data if `data/diabetic_data.csv` exists, otherwise on synthetic data).

## How it works

- **No leakage:** the test set is split off first; imputation and encoding live inside the sklearn
  `Pipeline`, so they are fitted on training data only. One stay per patient is kept, so no patient
  appears in both training and test data.
- **Encoding:** categories are ordinal-encoded (not one-hot), so each LIME/SHAP feature is exactly one
  input field of the app.
- **Same output for both methods:** LIME and SHAP both explain the model's probability of readmission
  within 30 days. SHAP uses `TreeExplainer(model_output="probability")` with a 100-row background
  sample, so its baseline and values are on the probability scale.
- **Diagnostics shown per prediction:**
  - LIME: local fidelity (weighted R²), the black-box prediction, and the surrogate's prediction
  - SHAP: baseline (expected value), reconstructed output (baseline + sum of SHAP values), absolute
    reconstruction error
  - Agreement: top-3 agreement = (features in both top-3 lists) / 3, and directional agreement =
    share of those shared features that both methods push in the same direction
- **Deployment:** the app loads `artifacts/` once with `st.cache_resource` and never retrains.

## Deployment (Streamlit Community Cloud)

New app → this repository → branch `main` → main file `app.py` → Advanced settings → Python 3.12.

## CI

`.github/workflows/ci.yml` installs the pinned dependencies and runs `tests/test_smoke.py` on every
push: artifacts load and match the schema, validation rejects bad input, a prediction is a valid
probability, SHAP reconstructs the model output, and the app renders and handles a submitted form.

## Team

| Member | Responsibility |
| --- | --- |
| Raviha Ahmed (A) | Data, preprocessing, models, tuning (`src/features.py`, `src/train.py`) |
| Hamna Hammad (B) | Explainability and evaluation (`src/explain.py`, `scripts/evaluate_explanations.py`) |
| Hafsa Tanveer (C) | App, deployment, CI, README (`app.py`, `src/validate.py`, `.github/`) |
