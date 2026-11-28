"""Shared helpers for candidate retraining and model promotion.

Both ``retrain.py`` and ``promote.py`` import from here so that they use
exactly the same feature preparation and the same fixed evaluation holdout.
"""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split


# ------------------------------------------------------------------
# Paths
# ------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "cicids2017_processed.parquet"
)

# Optional analyst-confirmed flows (feature columns + Target). If this file
# exists, retrain.py adds it to the TRAINING set only (never the holdout).
FEEDBACK_PATH = PROJECT_ROOT / "data" / "feedback" / "labelled_flows.csv"

MODEL_DIR = PROJECT_ROOT / "models"

PRODUCTION_MODEL_PATH = MODEL_DIR / "nids_random_forest.joblib"
CANDIDATE_MODEL_PATH = MODEL_DIR / "nids_random_forest_candidate.joblib"

PRODUCTION_METRICS_PATH = MODEL_DIR / "production_metrics.json"
CANDIDATE_METRICS_PATH = MODEL_DIR / "candidate_metrics.json"
PROMOTION_LOG_PATH = MODEL_DIR / "promotion_log.json"


# ------------------------------------------------------------------
# Fixed holdout split. Must match src/models/train.py so the holdout rows
# are never seen by the production model or by any candidate.
# ------------------------------------------------------------------

TEST_SIZE = 0.20
SPLIT_SEED = 42


# ------------------------------------------------------------------
# Data
# ------------------------------------------------------------------

def load_processed_data():
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found: {PROCESSED_DATA_PATH}"
        )

    df = pd.read_parquet(PROCESSED_DATA_PATH)
    print(f"Dataset shape: {df.shape}")
    return df


def prepare_features(df):
    """Same preparation as train.py: numeric features only, no inf/NaN."""

    df = df.drop(columns=["Label"], errors="ignore")

    if "Target" not in df.columns:
        raise ValueError("Target column not found in processed dataset.")

    X = df.drop(columns=["Target"]).select_dtypes(include=["number"])
    X = X.replace([np.inf, -np.inf], 0).fillna(0)
    y = df["Target"]

    print(f"Feature count: {X.shape[1]}  Samples: {X.shape[0]:,}")
    return X, y


def split_data(X, y):
    """The one fixed train/holdout split used everywhere."""

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SPLIT_SEED,
        stratify=y,
    )


def load_feedback(feature_columns, path=FEEDBACK_PATH):
    """Load optional labelled feedback flows.

    Returns (X, y) or None when the file does not exist. The CSV must
    contain every model feature column plus a Target column (0 or 1).
    """

    path = Path(path)

    if not path.exists():
        return None

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.replace(" ", "_")

    if "Target" not in df.columns:
        raise ValueError(f"{path} has no Target column.")

    missing = [c for c in feature_columns if c not in df.columns]

    if missing:
        raise ValueError(
            f"{path} is missing {len(missing)} feature columns, "
            f"for example: {missing[:3]}"
        )

    if not set(df["Target"].unique()) <= {0, 1}:
        raise ValueError("Feedback Target values must be 0 or 1.")

    X = (
        df[list(feature_columns)]
        .apply(pd.to_numeric, errors="coerce")
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
    )

    return X, df["Target"].astype(int)


# ------------------------------------------------------------------
# Metrics
# ------------------------------------------------------------------

def evaluate(model, X_test, y_test):
    """Evaluate a model on the holdout, aligning columns to the model."""

    names = list(model.feature_names_in_)
    missing = [c for c in names if c not in X_test.columns]

    if missing:
        raise ValueError(
            f"Holdout is missing model features, for example: {missing[:3]}"
        )

    predictions = model.predict(X_test[names])

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "false_positive_rate": float(fp / (fp + tn)) if (fp + tn) else 0.0,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "holdout_samples": int(len(y_test)),
    }


def print_metrics(title, metrics):
    print()
    print("=" * 60)
    print(title)
    print("=" * 60)
    print(f"Accuracy            : {metrics['accuracy']:.6f}")
    print(f"Precision           : {metrics['precision']:.6f}")
    print(f"Recall              : {metrics['recall']:.6f}")
    print(f"F1                  : {metrics['f1']:.6f}")
    print(f"False positive rate : {metrics['false_positive_rate']:.6f}")
    print(
        f"Confusion matrix    : TN={metrics['true_negatives']:,} "
        f"FP={metrics['false_positives']:,} "
        f"FN={metrics['false_negatives']:,} "
        f"TP={metrics['true_positives']:,}"
    )


# ------------------------------------------------------------------
# Safe file writing
# ------------------------------------------------------------------

def write_json(path, data):
    """Write JSON through a temp file so a crash never leaves a half file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temp = path.with_suffix(path.suffix + ".tmp")

    with open(temp, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4)

    os.replace(temp, path)