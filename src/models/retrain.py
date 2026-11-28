from pathlib import Path
from datetime import datetime
import json
import shutil

import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


# ============================================================
# NIDS MLOps CANDIDATE MODEL RETRAINING
# ============================================================
#
# Purpose:
#
#   1. Load the processed CICIDS2017 dataset.
#   2. Train a new candidate Random Forest model.
#   3. Evaluate the candidate model.
#   4. Save the candidate model separately.
#   5. Save evaluation metrics.
#
# IMPORTANT:
#
# This script does NOT replace the production model.
#
# The candidate model will later be evaluated against the
# current production model before promotion.
#
# ============================================================


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "cicids2017_processed.parquet"
)

MODEL_DIR = PROJECT_ROOT / "models"

CURRENT_MODEL_PATH = (
    MODEL_DIR
    / "nids_random_forest.joblib"
)

CANDIDATE_MODEL_PATH = (
    MODEL_DIR
    / "nids_random_forest_candidate.joblib"
)

METRICS_PATH = (
    MODEL_DIR
    / "candidate_metrics.json"
)


# ============================================================
# TRAINING CONFIGURATION
# ============================================================

TEST_SIZE = 0.20

RANDOM_STATE = 42

N_ESTIMATORS = 100


# ============================================================
# LOAD DATA
# ============================================================

def load_processed_data():

    print("=" * 60)
    print("NIDS MLOps CANDIDATE MODEL RETRAINING")
    print("=" * 60)

    print()
    print("Loading processed dataset...")

    if not PROCESSED_DATA_PATH.exists():

        raise FileNotFoundError(
            "Processed dataset not found:\n"
            f"{PROCESSED_DATA_PATH}"
        )

    df = pd.read_parquet(
        PROCESSED_DATA_PATH
    )

    print(
        f"Dataset shape: {df.shape}"
    )

    return df


# ============================================================
# PREPARE FEATURES
# ============================================================

def prepare_features(df):

    print()
    print("Preparing features...")

    df = df.copy()

    # Remove original text label.
    df = df.drop(
        columns=["Label"],
        errors="ignore",
    )

    if "Target" not in df.columns:

        raise ValueError(
            "Target column not found."
        )

    # Separate features and target.
    X = df.drop(
        columns=["Target"]
    )

    y = df["Target"]

    # Keep numerical features only.
    X = X.select_dtypes(
        include=["number"]
    )

    # Replace infinite values.
    X = X.replace(
        [float("inf"), float("-inf")],
        0,
    )

    # Fill missing values.
    X = X.fillna(0)

    print(
        f"Feature count: {X.shape[1]}"
    )

    print(
        f"Samples: {X.shape[0]:,}"
    )

    print()
    print("Target distribution:")

    print(
        y.value_counts()
        .sort_index()
        .to_string()
    )

    return X, y


# ============================================================
# TRAIN CANDIDATE MODEL
# ============================================================

def train_candidate_model(
    X_train,
    y_train,
):

    print()
    print("=" * 60)
    print("TRAINING CANDIDATE RANDOM FOREST")
    print("=" * 60)

    print()

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )

    model.fit(
        X_train,
        y_train,
    )

    print()
    print(
        "Candidate model training completed."
    )

    return model


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
):

    print()
    print("=" * 60)
    print("CANDIDATE MODEL EVALUATION")
    print("=" * 60)

    predictions = model.predict(
        X_test
    )

    accuracy = accuracy_score(
        y_test,
        predictions,
    )

    precision = precision_score(
        y_test,
        predictions,
        zero_division=0,
    )

    recall = recall_score(
        y_test,
        predictions,
        zero_division=0,
    )

    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0,
    )

    print()
    print(
        f"Accuracy : {accuracy:.6f}"
    )

    print(
        f"Precision: {precision:.6f}"
    )

    print(
        f"Recall   : {recall:.6f}"
    )

    print(
        f"F1 Score : {f1:.6f}"
    )

    print()
    print("Classification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=[
                "Benign",
                "Attack",
            ],
            zero_division=0,
        )
    )

    print("Confusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predictions,
        )
    )

    metrics = {
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "model_type": "RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "test_samples": int(len(y_test)),
        "feature_count": int(
            X_test.shape[1]
        ),
    }

    return metrics


# ============================================================
# SAVE CANDIDATE MODEL
# ============================================================

def save_candidate_model(model):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        model,
        CANDIDATE_MODEL_PATH,
    )

    print()
    print(
        "Candidate model saved to:"
    )

    print(
        CANDIDATE_MODEL_PATH
    )


# ============================================================
# SAVE METRICS
# ============================================================

def save_metrics(metrics):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(
        METRICS_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4,
        )

    print()
    print(
        "Candidate metrics saved to:"
    )

    print(
        METRICS_PATH
    )


# ============================================================
# CHECK CURRENT MODEL
# ============================================================

def check_current_model():

    print()

    if CURRENT_MODEL_PATH.exists():

        print(
            "Current production model found:"
        )

        print(
            CURRENT_MODEL_PATH
        )

        return True

    print(
        "No current production model found."
    )

    return False


# ============================================================
# MAIN
# ============================================================

def main():

    try:

        # ----------------------------------------------------
        # LOAD DATA
        # ----------------------------------------------------

        df = load_processed_data()

        # ----------------------------------------------------
        # PREPARE FEATURES
        # ----------------------------------------------------

        X, y = prepare_features(
            df
        )

        # ----------------------------------------------------
        # TRAIN / TEST SPLIT
        # ----------------------------------------------------

        print()
        print(
            "Creating training and testing sets..."
        )

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=TEST_SIZE,
                random_state=RANDOM_STATE,
                stratify=y,
            )
        )

        print()
        print(
            f"Training samples: {len(X_train):,}"
        )

        print(
            f"Testing samples : {len(X_test):,}"
        )

        # ----------------------------------------------------
        # TRAIN
        # ----------------------------------------------------

        model = train_candidate_model(
            X_train,
            y_train,
        )

        # ----------------------------------------------------
        # EVALUATE
        # ----------------------------------------------------

        metrics = evaluate_model(
            model,
            X_test,
            y_test,
        )

        # ----------------------------------------------------
        # SAVE CANDIDATE
        # ----------------------------------------------------

        save_candidate_model(
            model
        )

        # ----------------------------------------------------
        # SAVE METRICS
        # ----------------------------------------------------

        save_metrics(
            metrics
        )

        # ----------------------------------------------------
        # CURRENT MODEL STATUS
        # ----------------------------------------------------

        check_current_model()

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        print()
        print("=" * 60)
        print("CANDIDATE MODEL READY")
        print("=" * 60)

        print()

        print(
            f"Accuracy : {metrics['accuracy']:.6f}"
        )

        print(
            f"Precision: {metrics['precision']:.6f}"
        )

        print(
            f"Recall   : {metrics['recall']:.6f}"
        )

        print(
            f"F1 Score : {metrics['f1_score']:.6f}"
        )

        print()

        print(
            "Candidate model has NOT been promoted."
        )

        print(
            "It will be compared with the production "
            "model in the next MLOps step."
        )

        print()

        print("=" * 60)

    except Exception as e:

        print()
        print(
            "=" * 60
        )

        print(
            "CANDIDATE RETRAINING FAILED"
        )

        print(
            "=" * 60
        )

        print()

        print(
            str(e)
        )

        print()


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()