"""Feature definitions, raw-data cleaning and the preprocessing step.

Owner: A (data + modeling). B and C rely on:
  * load_schema() / feature_names() / categorical_features()
  * prepare(raw_df) -> (X, y) with exactly the schema's columns
  * build_preprocessor() -> the "prep" step of the saved Pipeline

Encoding rule (team contract): ordinal encoding, NOT one-hot, so every
LIME / SHAP feature maps straight back to one input in the app.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from src.config import SCHEMA_PATH


# ----------------------------------------------------------------------------
# Schema helpers
# ----------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_schema() -> dict:
    with open(SCHEMA_PATH, encoding="utf-8") as f:
        return json.load(f)


def feature_specs() -> list[dict]:
    return load_schema()["features"]


def feature_names() -> list[str]:
    return [f["name"] for f in feature_specs()]


def numeric_features() -> list[str]:
    return [f["name"] for f in feature_specs() if f["type"] != "categorical"]


def categorical_features() -> list[str]:
    return [f["name"] for f in feature_specs() if f["type"] == "categorical"]


def default_row() -> pd.DataFrame:
    """One observation filled with the schema defaults (used by the app and tests)."""
    return pd.DataFrame([{f["name"]: f["default"] for f in feature_specs()}])[feature_names()]


# ----------------------------------------------------------------------------
# Raw UCI data -> model features
# ----------------------------------------------------------------------------
# Discharge codes meaning the patient died or went to hospice: cannot be readmitted.
DEATH_OR_HOSPICE = {11, 13, 14, 19, 20, 21}

ADMISSION_TYPE = {1: "Emergency", 2: "Urgent", 3: "Elective"}
ADMISSION_SOURCE = {7: "Emergency room", 1: "Physician referral", 2: "Physician referral",
                    4: "Transfer", 5: "Transfer", 6: "Transfer", 10: "Transfer",
                    18: "Transfer", 22: "Transfer", 25: "Transfer", 26: "Transfer"}
DISCHARGE = {1: "Home", 6: "Home with health service", 8: "Home with health service",
             2: "Care facility", 3: "Care facility", 4: "Care facility", 5: "Care facility",
             15: "Care facility", 22: "Care facility", 23: "Care facility", 24: "Care facility",
             27: "Care facility", 28: "Care facility", 29: "Care facility", 30: "Care facility"}


def icd9_group(code) -> str:
    """Group an ICD-9 code into the 9 categories used by Strack et al. (2014)."""
    if pd.isna(code) or code == "?":
        return "Other"
    code = str(code)
    if code.startswith(("V", "E")):
        return "Other"
    try:
        value = float(code)
    except ValueError:
        return "Other"
    if 390 <= value <= 459 or int(value) == 785:
        return "Circulatory"
    if 460 <= value <= 519 or int(value) == 786:
        return "Respiratory"
    if 520 <= value <= 579 or int(value) == 787:
        return "Digestive"
    if int(value) == 250:
        return "Diabetes"
    if 800 <= value <= 999:
        return "Injury"
    if 710 <= value <= 739:
        return "Musculoskeletal"
    if 580 <= value <= 629 or int(value) == 788:
        return "Genitourinary"
    if 140 <= value <= 239:
        return "Neoplasms"
    return "Other"


def prepare(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Clean the raw UCI table and return (X, y) with exactly the schema's columns.

    Decisions here match the team plan. A: extend/adjust, but keep the output
    columns identical to schema.json (or update the schema with the team).
    """
    df = raw.replace("?", np.nan).copy()

    # 1) Remove patients who died or went to hospice.
    df = df[~df["discharge_disposition_id"].isin(DEATH_OR_HOSPICE)]

    # 2) One stay per patient (first encounter) so no patient is in both train and test.
    df = df.sort_values("encounter_id").drop_duplicates("patient_nbr", keep="first")

    out = pd.DataFrame(index=df.index)
    out["age"] = df["age"]
    out["gender"] = df["gender"].where(df["gender"].isin(["Female", "Male"]))
    out["race"] = df["race"].fillna("Unknown")
    out["admission_type"] = df["admission_type_id"].map(ADMISSION_TYPE).fillna("Other")
    out["admission_source"] = df["admission_source_id"].map(ADMISSION_SOURCE).fillna("Other")
    out["discharge_disposition"] = df["discharge_disposition_id"].map(DISCHARGE).fillna("Other")
    for col in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
                "number_diagnoses", "number_outpatient", "number_emergency", "number_inpatient"]:
        out[col] = df[col]
    for i in (1, 2, 3):
        out[f"diag_{i}_group"] = df[f"diag_{i}"].map(icd9_group)
    # Newer UCI files store "not tested" as NaN, older ones as the string "None".
    out["A1Cresult"] = df["A1Cresult"].replace("None", np.nan).fillna("Not tested")
    out["max_glu_serum"] = df["max_glu_serum"].replace("None", np.nan).fillna("Not tested")
    for drug in ["insulin", "metformin", "glipizide", "glyburide"]:
        out[drug] = df[drug]
    out["change"] = df["change"]
    out["diabetesMed"] = df["diabetesMed"]

    y = (df["readmitted"] == load_schema()["target"]["positive_value"]).astype(int)
    y.name = load_schema()["target"]["name"]
    return out[feature_names()], y


# ----------------------------------------------------------------------------
# Preprocessing step of the saved Pipeline
# ----------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Impute + ordinal-encode. Output keeps the ORIGINAL feature names and order."""
    cats = categorical_features()
    categories = [next(f["categories"] for f in feature_specs() if f["name"] == c) for c in cats]
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=categories, handle_unknown="use_encoded_value",
                                  unknown_value=-1, dtype=float)),
    ])
    num_pipe = SimpleImputer(strategy="median")
    pre = ColumnTransformer(
        [("num", num_pipe, numeric_features()), ("cat", cat_pipe, cats)],
        verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    return pre
