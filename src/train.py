"""Train the readmission model from the raw UCI data.

Run from the repo root:  python -m src.train
Writes: artifacts/ (model and files for the app) and experiments/ (records).
"""
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "diabetic_data.csv"
ARTIFACTS = ROOT / "artifacts"
EXPERIMENTS = ROOT / "experiments"
SEED = 42

DEATH_OR_HOSPICE = [11, 13, 14, 19, 20, 21]          # see data/IDS_mapping.csv
ID_CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]
DRUG_COLS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride",
             "acetohexamide", "glipizide", "glyburide", "tolbutamide", "pioglitazone",
             "rosiglitazone", "acarbose", "miglitol", "troglitazone", "tolazamide",
             "examide", "citoglipton", "insulin", "glyburide-metformin",
             "glipizide-metformin", "glimepiride-pioglitazone",
             "metformin-rosiglitazone", "metformin-pioglitazone"]


# Part 1: cleaning (same steps as notebooks/01_eda_and_cleaning.ipynb)

def icd9_group(code):
    """Group an ICD-9 code into one of 9 families (Strack et al., 2014)."""
    if pd.isna(code):
        return "Missing"
    if code.startswith(("V", "E")):
        return "Other"
    n = int(float(code))
    if 390 <= n <= 459 or n == 785: return "Circulatory"
    if 460 <= n <= 519 or n == 786: return "Respiratory"
    if 520 <= n <= 579 or n == 787: return "Digestive"
    if n == 250:                    return "Diabetes"
    if 800 <= n <= 999:             return "Injury"
    if 710 <= n <= 739:             return "Musculoskeletal"
    if 580 <= n <= 629 or n == 788: return "Genitourinary"
    if 140 <= n <= 239:             return "Neoplasms"
    return "Other"


def load_and_clean(path=DATA_PATH):
    """Raw CSV -> clean table. Returns (df, features, num_cols, cat_cols)."""
    # only "?" means missing ("None" in A1Cresult means "not tested")
    df = pd.read_csv(path, na_values=["?"], keep_default_na=False, low_memory=False)

    # one stay per patient, so nobody is in both train and test
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")
    df = df[~df["discharge_disposition_id"].isin(DEATH_OR_HOSPICE)]
    df = df[df["gender"] != "Unknown/Invalid"]

    df["target"] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["weight", "encounter_id", "patient_nbr", "readmitted"])

    for col in ["race", "payer_code", "medical_specialty"]:
        df[col] = df[col].fillna("Unknown")
    for col in ["diag_1", "diag_2", "diag_3"]:
        df[col] = df[col].apply(icd9_group)


    # these are category codes, not real numbers
    for col in ID_CODE_COLS:
        df[col] = df[col].astype(str)

    features = [c for c in df.columns if c != "target"]
    num_cols = df[features].select_dtypes("number").columns.tolist()
    cat_cols = [c for c in features if c not in num_cols]
    return df, num_cols + cat_cols, num_cols, cat_cols



# Part 2: split and model definitions

from scipy.stats import loguniform, randint, uniform
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from lightgbm import LGBMClassifier

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def split(df, features):
    """Lock away 20% as the test set before anything else happens."""
    return train_test_split(df[features], df["target"], test_size=0.2,
                            stratify=df["target"], random_state=SEED)


def make_logreg(num_cols, cat_cols):
    """Interpretable baseline: scaled numbers + one-hot categories."""
    prep = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), num_cols),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), cat_cols),
    ])
    return Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=2000))])


def make_tree_prep(num_cols, cat_cols):
    """Ordinal encoding: each input stays one column, so LIME/SHAP map back to it."""
    return ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1, min_frequency=50), cat_cols),
    ], verbose_feature_names_out=False).set_output(transform="pandas")


def make_lgbm(num_cols, cat_cols):
    return Pipeline([("prep", make_tree_prep(num_cols, cat_cols)),
                     ("model", LGBMClassifier(random_state=SEED, verbose=-1))])


def make_rf(num_cols, cat_cols):
    return Pipeline([("prep", make_tree_prep(num_cols, cat_cols)),
                     ("model", RandomForestClassifier(random_state=SEED, n_jobs=-1))])


LGBM_SEARCH = {
    "model__n_estimators":      randint(100, 500),
    "model__learning_rate":     loguniform(0.01, 0.1),
    "model__num_leaves":        randint(8, 64),
    "model__min_child_samples": randint(20, 300),
    "model__subsample":         uniform(0.6, 0.4),
    "model__subsample_freq":    [1],
    "model__colsample_bytree":  uniform(0.5, 0.5),
    "model__reg_lambda":        loguniform(1e-3, 10),
}
RF_SEARCH = {
    "model__n_estimators":     randint(150, 400),
    "model__max_depth":        randint(6, 20),
    "model__min_samples_leaf": randint(5, 100),
    "model__max_features":     ["sqrt", 0.3, 0.5],
}



# Part 3: experiments (every run is recorded)

from sklearn.model_selection import RandomizedSearchCV, cross_val_score


def run_cv(name, model, X, y, records):
    """Plain 5-fold CV for one model with fixed settings."""
    start = time.time()
    scores = cross_val_score(model, X, y, cv=CV, scoring="roc_auc", n_jobs=1)
    records.append({"model": name, "params": "{}", "cv_auc_mean": round(scores.mean(), 4),
                    "cv_auc_std": round(scores.std(), 4),
                    "seconds": round(time.time() - start, 1)})
    print(f"{name}: CV ROC-AUC {scores.mean():.4f}")


def run_search(name, model, space, n_iter, X, y, records):
    """Random search over settings. n_jobs=1 avoids the Windows freeze we hit."""
    search = RandomizedSearchCV(model, space, n_iter=n_iter, cv=CV, scoring="roc_auc",
                                n_jobs=1, random_state=SEED, verbose=1)
    search.fit(X, y)
    res = search.cv_results_
    for i, params in enumerate(res["params"]):
        records.append({"model": name,
                        "params": str({k.replace("model__", ""): v for k, v in params.items()}),
                        "cv_auc_mean": round(res["mean_test_score"][i], 4),
                        "cv_auc_std": round(res["std_test_score"][i], 4),
                        "seconds": round(res["mean_fit_time"][i], 1)})
    print(f"{name}: best CV ROC-AUC {search.best_score_:.4f}")
    return search



# Part 4: cutoff (from training data only) and the one-time test evaluation

from sklearn.base import clone
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import cross_val_predict


def choose_cutoff(model, X, y):
    """Cutoff with the best F1 on out-of-fold training predictions (never the test set)."""
    oof = cross_val_predict(clone(model), X, y, cv=CV, method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    f1s = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[f1s[:-1].argmax()])


def evaluate(final, baseline, cutoff, X_test, y_test):
    """Score the final model and the baseline on the test set."""
    p = final.predict_proba(X_test)[:, 1]
    p_lr = baseline.predict_proba(X_test)[:, 1]
    pred = (p >= cutoff).astype(int)
    return {
        "threshold": round(cutoff, 4),
        "test_roc_auc": round(roc_auc_score(y_test, p), 4),
        "test_pr_auc": round(average_precision_score(y_test, p), 4),
        "test_precision": round(precision_score(y_test, pred), 4),
        "test_recall": round(recall_score(y_test, pred), 4),
        "test_f1": round(f1_score(y_test, pred), 4),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "logreg_test_roc_auc": round(roc_auc_score(y_test, p_lr), 4),
        "logreg_test_pr_auc": round(average_precision_score(y_test, p_lr), 4),
    }




# Part 5: save artifacts and records, and run everything in order

def to_plain(v):
    """numpy numbers -> normal Python numbers, so json can save them."""
    return v.item() if hasattr(v, "item") else v


def save_all(final, X_train, X_test, y_test, features, num_cols, cat_cols,
             cutoff, search, test_results, records):
    ARTIFACTS.mkdir(exist_ok=True)
    EXPERIMENTS.mkdir(exist_ok=True)
    prep = final.named_steps["prep"]

    # model + samples for SHAP and LIME (same names as before)
    joblib.dump(final, ARTIFACTS / "model.joblib")
    joblib.dump(prep.transform(X_train.sample(100, random_state=42)), ARTIFACTS / "background.joblib")
    joblib.dump(prep.transform(X_train.sample(1000, random_state=0)), ARTIFACTS / "lime_train.joblib")

    # schema.json: what the app form and validation are built from
    schema = {"feature_order": features, "features": [],
              "threshold": round(cutoff, 4), "model": type(final.named_steps["model"]).__name__}
    for col in features:
        if col in num_cols:
            schema["features"].append({"name": col, "type": "number",
                                       "min": int(X_train[col].min()), "max": int(X_train[col].max()),
                                       "default": int(X_train[col].median())})
        else:
            schema["features"].append({"name": col, "type": "category",
                                       "allowed": sorted(X_train[col].unique().tolist()),
                                       "default": X_train[col].mode()[0]})
    (ARTIFACTS / "schema.json").write_text(json.dumps(schema, indent=2))

    # category_mappings.json: the number the encoder gives each category
    defaults = {f["name"]: f["default"] for f in schema["features"]}
    mappings = {}
    for col in cat_cols:
        values = sorted(X_train[col].unique().tolist())
        rows = pd.DataFrame([defaults] * len(values))[features]
        rows[col] = values
        mappings[col] = {v: int(c) for v, c in zip(values, prep.transform(rows)[col])}
    (ARTIFACTS / "category_mappings.json").write_text(json.dumps(mappings, indent=2))

    # raw test set for the explanation evaluation
    X_test.assign(target=y_test).to_csv(ARTIFACTS / "test.csv", index=False)

    # experiment records
    pd.DataFrame(records).to_csv(EXPERIMENTS / "results.csv", index=False)
    test_results = {"model": schema["model"],
                    "params": {k.replace("model__", ""): to_plain(v) for k, v in search.best_params_.items()},
                    "cv_roc_auc": round(search.best_score_, 4), **test_results}
    (EXPERIMENTS / "test_results.json").write_text(json.dumps(test_results, indent=2))


def main():
    records = []
    df, features, num_cols, cat_cols = load_and_clean()
    X_train, X_test, y_train, y_test = split(df, features)

    # drop drugs that almost nobody received, decided on TRAINING rows only
    drugs = [c for c in DRUG_COLS if c in X_train.columns]
    share_no = (X_train[drugs] == "No").mean()
    rare = share_no[share_no > 0.98].index.tolist()
    X_train, X_test = X_train.drop(columns=rare), X_test.drop(columns=rare)
    features = [c for c in features if c not in rare]
    cat_cols = [c for c in cat_cols if c not in rare]    

    print(f"Train {X_train.shape}, test {X_test.shape}, positive rate {y_train.mean():.3f}")

    baseline = make_logreg(num_cols, cat_cols)
    run_cv("LogisticRegression", baseline, X_train, y_train, records)
    baseline.fit(X_train, y_train)
    run_cv("LightGBM (default)", make_lgbm(num_cols, cat_cols), X_train, y_train, records)

    lgbm = run_search("LightGBM", make_lgbm(num_cols, cat_cols), LGBM_SEARCH, 15, X_train, y_train, records)
    rf = run_search("RandomForest", make_rf(num_cols, cat_cols), RF_SEARCH, 10, X_train, y_train, records)

    best = lgbm if lgbm.best_score_ >= rf.best_score_ else rf      # pick by CV, not by test
    final = best.best_estimator_
    print("Final model:", type(final.named_steps["model"]).__name__)

    cutoff = choose_cutoff(final, X_train, y_train)
    test_results = evaluate(final, baseline, cutoff, X_test, y_test)
    print("Test results:", test_results)

    save_all(final, X_train, X_test, y_test, features, num_cols, cat_cols,
             cutoff, best, test_results, records)
    print("Saved artifacts/ and experiments/")


if __name__ == "__main__":
    main()