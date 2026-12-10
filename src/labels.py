"""Human-readable names for the app. Display only: the model always receives the raw values.

ID meanings come from IDS_mapping.csv, which ships with the UCI
"Diabetes 130-US Hospitals" dataset.
"""
from __future__ import annotations

FEATURE_LABELS = {
    "time_in_hospital": "Days in hospital",
    "num_lab_procedures": "Lab tests during stay",
    "num_procedures": "Non-lab procedures during stay",
    "num_medications": "Distinct medications given",
    "number_outpatient": "Outpatient visits, past year",
    "number_emergency": "Emergency visits, past year",
    "number_inpatient": "Inpatient stays, past year",
    "number_diagnoses": "Number of diagnoses recorded",
    "race": "Race",
    "gender": "Gender",
    "age": "Age group",
    "admission_type_id": "Admission type",
    "discharge_disposition_id": "Discharged to",
    "admission_source_id": "Admitted from",
    "payer_code": "Insurance payer code",
    "medical_specialty": "Admitting physician's specialty",
    "diag_1": "Primary diagnosis group",
    "diag_2": "Secondary diagnosis group",
    "diag_3": "Additional diagnosis group",
    "max_glu_serum": "Max glucose serum test",
    "A1Cresult": "HbA1c test",
    "metformin": "Metformin",
    "glimepiride": "Glimepiride",
    "glipizide": "Glipizide",
    "glyburide": "Glyburide",
    "pioglitazone": "Pioglitazone",
    "rosiglitazone": "Rosiglitazone",
    "insulin": "Insulin",
    "change": "Diabetes medication changed",
    "diabetesMed": "On any diabetes medication",
}

FEATURE_HELP = {
    "number_outpatient": "Outpatient visits in the year before this stay.",
    "number_emergency": "Emergency visits in the year before this stay.",
    "number_inpatient": "Inpatient stays in the year before this stay.",
    "payer_code": "Insurance payer as coded in the dataset. 'Unknown' = not recorded.",
    "medical_specialty": "Specialty of the admitting physician. Type to search.",
    "diag_1": "ICD-9 diagnosis grouped into families. 'Missing' = not recorded.",
    "max_glu_serum": "'None' = test not done.",
    "A1Cresult": "'None' = test not done.",
    "change": "Ch = changed during the stay.",
}

ADMISSION_TYPE = {
    "1": "Emergency", "2": "Urgent", "3": "Elective", "4": "Newborn",
    "5": "Not available", "6": "Not recorded (NULL)", "7": "Trauma center", "8": "Not mapped",
}

DISCHARGE_DISPOSITION = {
    "1": "Home",
    "2": "Another short-term hospital",
    "3": "Skilled nursing facility",
    "4": "Intermediate care facility",
    "5": "Another inpatient care institution",
    "6": "Home with home health service",
    "7": "Left against medical advice",
    "8": "Home under care of home IV provider",
    "9": "Admitted as inpatient to this hospital",
    "10": "Neonate to another hospital for aftercare",
    "12": "Still patient / expected to return for outpatient care",
    "15": "Medicare-approved swing bed in this institution",
    "16": "Another institution for outpatient services",
    "17": "This institution for outpatient services",
    "18": "Not recorded (NULL)",
    "22": "Rehabilitation facility",
    "23": "Long-term care hospital",
    "24": "Nursing facility (Medicaid, not Medicare)",
    "25": "Not mapped",
    "27": "Federal health care facility",
    "28": "Psychiatric hospital",
}

ADMISSION_SOURCE = {
    "1": "Physician referral",
    "2": "Clinic referral",
    "3": "HMO referral",
    "4": "Transfer from a hospital",
    "5": "Transfer from a skilled nursing facility",
    "6": "Transfer from another health care facility",
    "7": "Emergency room",
    "8": "Court / law enforcement",
    "9": "Not available",
    "10": "Transfer from critical access hospital",
    "11": "Normal delivery",
    "13": "Sick baby",
    "14": "Extramural birth",
    "17": "Not recorded (NULL)",
    "20": "Not mapped",
    "22": "Transfer from same hospital (separate claim)",
    "25": "Transfer from ambulatory surgery center",
}

VALUE_LABELS = {
    "admission_type_id": ADMISSION_TYPE,
    "discharge_disposition_id": DISCHARGE_DISPOSITION,
    "admission_source_id": ADMISSION_SOURCE,
    "max_glu_serum": {"None": "Not tested", "Norm": "Normal"},
    "A1Cresult": {"None": "Not tested", "Norm": "Normal"},
    "change": {"Ch": "Yes (changed)", "No": "No"},
}


def feature_label(name: str) -> str:
    return FEATURE_LABELS.get(name, name.replace("_", " "))


def value_label(feature: str, value) -> str:
    """Readable text for a category value; ID columns keep their code in brackets."""
    value = str(value)
    text = VALUE_LABELS.get(feature, {}).get(value)
    if text is None:
        return value
    return f"{text} ({value})" if feature.endswith("_id") else text
