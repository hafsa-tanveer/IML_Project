"""Shared paths and constants. Every script imports from here so file names stay in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"
EXPERIMENTS = ROOT / "experiments"

SCHEMA_PATH = ARTIFACTS / "schema.json"
MODEL_PATH = ARTIFACTS / "model.joblib"            # full sklearn Pipeline: steps "prep" -> "model"
BACKGROUND_PATH = ARTIFACTS / "background.joblib"  # ~100 ENCODED training rows (DataFrame) for SHAP
LIME_TRAIN_PATH = ARTIFACTS / "lime_train.joblib"  # ~1000 ENCODED training rows (DataFrame) for LIME
METADATA_PATH = ARTIFACTS / "metadata.json"        # what the model was trained on, threshold, versions
TEST_SAMPLE_PATH = ARTIFACTS / "test_sample.csv"   # RAW held-out rows + label, for the explanation evaluation

RAW_DATA_PATH = DATA / "diabetic_data.csv"         # UCI download, not committed

RANDOM_STATE = 42
