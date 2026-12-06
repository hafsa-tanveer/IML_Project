"""Real training: baselines, black-box models, tuning, final model, artifacts.

Owner: A. This is an outline with the shared pieces wired in; fill in the TODOs.
Run from the repo root:  python -m src.train

Contract (do not break, the app depends on it):
  * final model = Pipeline([("prep", build_preprocessor()), ("model", <classifier>)])
  * save it with save_artifacts(...) so every file name/format matches
"""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src import config
from src.features import prepare
from src.model_io import save_artifacts


def log_experiment(**record) -> None:
    """Append one tuning run to experiments/results.csv (our experiment record)."""
    path = config.EXPERIMENTS / "results.csv"
    pd.DataFrame([record]).to_csv(path, mode="a", header=not path.exists(), index=False)


def main() -> None:
    X, y = prepare(pd.read_csv(config.RAW_DATA_PATH))

    # Split FIRST. Everything after this point uses only the training data
    # until the final test-set evaluation.
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y,
                                              random_state=config.RANDOM_STATE)

    # TODO(A): baselines with stratified 5-fold CV on X_tr only
    #   - LogisticRegression (interpretable baseline; one-hot is fine here, it is not deployed)
    #   - RandomForestClassifier
    #   - LGBMClassifier / XGBClassifier inside Pipeline([("prep", build_preprocessor()), ("model", ...)])
    #   - handle imbalance with class_weight / scale_pos_weight (no resampling outside CV folds)
    # TODO(A): RandomizedSearchCV on the black-box models; call log_experiment(...) for each run
    # TODO(A): pick the final model by CV ROC-AUC, refit on X_tr, evaluate ONCE on X_te
    # TODO(A): choose the decision threshold on validation data (not on the test set)

    final_pipeline = None  # TODO(A)
    test_metrics: dict = {}  # TODO(A): roc_auc, f1, precision, recall
    threshold = 0.5          # TODO(A)

    if final_pipeline is None:
        raise SystemExit("Training not implemented yet; see TODOs in src/train.py")
    save_artifacts(final_pipeline, X_tr, X_te, y_te, trained_on="UCI Diabetes 130-US (final model)",
                   threshold=threshold, test_metrics=test_metrics)


if __name__ == "__main__":
    main()
