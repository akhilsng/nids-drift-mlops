from pathlib import Path
import json
import shutil
from datetime import datetime

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
from sklearn.model_selection import train_test_split


# ============================================================
# NIDS MLOps MODEL PROMOTION
# ============================================================
#
# Purpose:
#
#   1. Load the processed labelled dataset.
#   2. Create a deterministic evaluation dataset.
#   3. Evaluate the current production model.
#   4. Evaluate the candidate model.
#   5. Compare the F1 scores.
#   6. Promote the candidate only when it improves enough.
#   7. Backup the current production model before promotion.
#
# IMPORTANT:
#
# The candidate model NEVER replaces the production model
# unless the promotion gate is satisfied.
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

PRODUCTION_MODEL_PATH = (
    MODEL_DIR
    / "nids_random_forest.joblib"
)

CANDIDATE_MODEL_PATH = (
    MODEL_DIR
    / "nids_random_forest_candidate.joblib"
)

PRODUCTION_METRICS_PATH = (
    MODEL_DIR
    / "production_metrics.json"
)

CANDIDATE_METRICS_PATH = (
    MODEL_DIR
    / "candidate_metrics.json"
)

BACKUP_MODEL_PATH = (
    MODEL_DIR
    / "nids_random_forest_backup.joblib"
)

PROMOTION_LOG_PATH = (
    MODEL_DIR
    / "promotion_log.json"
)


# ============================================================
# EVALUATION CONFIGURATION
# ============================================================

TEST_SIZE = 0.20

RANDOM_STATE = 42


# ============================================================
# PROMOTION CONFIGURATION
# ============================================================
#
# Candidate must improve production F1 by at least this amount.
#
# Example:
#
# Production F1 = 0.995850
# Candidate F1  = 0.995900
#
# Improvement = 0.000050
#
# This is smaller than 0.000100, therefore the candidate
# will NOT be promoted.
#
# ============================================================

MIN_F1_IMPROVEMENT = 0.000100


# ============================================================
# LOAD PROCESSED DATA
# ============================================================

def load_processed_data():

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

    return X, y


# ============================================================
# CREATE DETERMINISTIC TEST DATA
# ============================================================

def create_test_data(X, y):

    print()
    print(
        "Creating deterministic evaluation dataset..."
    )

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print(
        f"Evaluation samples: {len(X_test):,}"
    )

    return X_test, y_test


# ============================================================
# EVALUATE MODEL
# ============================================================

def evaluate_model(
    model,
    X_test,
    y_test,
    model_name,
):

    print()
    print("=" * 60)
    print(
        f"EVALUATING {model_name.upper()}"
    )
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

    return {
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "model_name": model_name,
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "test_samples": int(
            len(y_test)
        ),
        "feature_count": int(
            X_test.shape[1]
        ),
    }


# ============================================================
# SAVE PRODUCTION METRICS
# ============================================================

def save_production_metrics(
    metrics
):

    with open(
        PRODUCTION_METRICS_PATH,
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
        "Production metrics saved:"
    )

    print(
        PRODUCTION_METRICS_PATH
    )


# ============================================================
# SAVE CANDIDATE METRICS
# ============================================================

def save_candidate_metrics(
    metrics
):

    with open(
        CANDIDATE_METRICS_PATH,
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
        "Candidate metrics saved:"
    )

    print(
        CANDIDATE_METRICS_PATH
    )


# ============================================================
# BACKUP PRODUCTION MODEL
# ============================================================

def backup_production_model():

    if not PRODUCTION_MODEL_PATH.exists():

        raise FileNotFoundError(
            "Production model not found:\n"
            f"{PRODUCTION_MODEL_PATH}"
        )

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    shutil.copy2(
        PRODUCTION_MODEL_PATH,
        BACKUP_MODEL_PATH,
    )

    print()
    print(
        "Production model backed up:"
    )

    print(
        BACKUP_MODEL_PATH
    )


# ============================================================
# PROMOTE CANDIDATE
# ============================================================

def promote_candidate():

    print()
    print(
        "Backing up current production model..."
    )

    backup_production_model()

    print()
    print(
        "Replacing production model with candidate..."
    )

    shutil.copy2(
        CANDIDATE_MODEL_PATH,
        PRODUCTION_MODEL_PATH,
    )

    print()
    print("=" * 60)
    print(
        "MODEL PROMOTED SUCCESSFULLY"
    )
    print("=" * 60)

    print()
    print(
        "Candidate model is now the production model."
    )

    print()
    print(
        "Production model:"
    )

    print(
        PRODUCTION_MODEL_PATH
    )


# ============================================================
# SAVE PROMOTION LOG
# ============================================================

def save_promotion_log(
    status,
    production_metrics,
    candidate_metrics,
    improvement,
):

    log = {
        "timestamp": datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        ),
        "promotion_status": status,
        "minimum_f1_improvement": (
            MIN_F1_IMPROVEMENT
        ),
        "production_f1": (
            production_metrics["f1"]
        ),
        "candidate_f1": (
            candidate_metrics["f1"]
        ),
        "f1_improvement": improvement,
        "production_model": str(
            PRODUCTION_MODEL_PATH
        ),
        "candidate_model": str(
            CANDIDATE_MODEL_PATH
        ),
        "backup_model": str(
            BACKUP_MODEL_PATH
        ),
    }

    with open(
        PROMOTION_LOG_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            log,
            file,
            indent=4,
        )

    print()
    print(
        "Promotion log saved:"
    )

    print(
        PROMOTION_LOG_PATH
    )


# ============================================================
# PROMOTION DECISION
# ============================================================

def make_promotion_decision(
    production_metrics,
    candidate_metrics,
):

    production_f1 = (
        production_metrics["f1"]
    )

    candidate_f1 = (
        candidate_metrics["f1"]
    )

    improvement = (
        candidate_f1 - production_f1
    )

    print()
    print("=" * 60)
    print(
        "MODEL COMPARISON"
    )
    print("=" * 60)

    print()

    print(
        f"Production F1        : {production_f1:.6f}"
    )

    print(
        f"Candidate F1         : {candidate_f1:.6f}"
    )

    print(
        f"F1 Improvement       : {improvement:+.6f}"
    )

    print(
        f"Required Improvement : "
        f"{MIN_F1_IMPROVEMENT:.6f}"
    )

    print()
    print("=" * 60)
    print(
        "PROMOTION DECISION"
    )
    print("=" * 60)

    # --------------------------------------------------------
    # PROMOTION GATE
    # --------------------------------------------------------

    if improvement >= MIN_F1_IMPROVEMENT:

        print()
        print(
            "Candidate model satisfies"
        )

        print(
            "the promotion gate."
        )

        print()
        print(
            "Candidate model performs"
        )

        print(
            "better than production."
        )

        print()
        print(
            "Promoting candidate model..."
        )

        promote_candidate()

        status = "PROMOTED"

    else:

        print()
        print(
            "Candidate model does NOT satisfy"
        )

        print(
            "the promotion gate."
        )

        print()
        print(
            "Candidate must improve F1 by at least:"
        )

        print(
            f"{MIN_F1_IMPROVEMENT:.6f}"
        )

        print()
        print(
            "Production model remains unchanged."
        )

        status = "NOT_PROMOTED"

    save_promotion_log(
        status,
        production_metrics,
        candidate_metrics,
        improvement,
    )

    return status


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print(
        "NIDS MLOps MODEL PROMOTION"
    )
    print("=" * 60)

    try:

        # ----------------------------------------------------
        # CHECK REQUIRED FILES
        # ----------------------------------------------------

        print()
        print(
            "Checking required model files..."
        )

        if not PRODUCTION_MODEL_PATH.exists():

            print()
            print(
                "ERROR: Production model not found."
            )

            print(
                PRODUCTION_MODEL_PATH
            )

            return

        if not CANDIDATE_MODEL_PATH.exists():

            print()
            print(
                "ERROR: Candidate model not found."
            )

            print(
                CANDIDATE_MODEL_PATH
            )

            return

        print(
            "Production model: FOUND"
        )

        print(
            "Candidate model : FOUND"
        )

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
        # CREATE TEST DATA
        # ----------------------------------------------------

        X_test, y_test = create_test_data(
            X,
            y,
        )

        # ----------------------------------------------------
        # LOAD MODELS
        # ----------------------------------------------------

        print()
        print(
            "Loading production model..."
        )

        production_model = joblib.load(
            PRODUCTION_MODEL_PATH
        )

        print(
            "Loading candidate model..."
        )

        candidate_model = joblib.load(
            CANDIDATE_MODEL_PATH
        )

        # ----------------------------------------------------
        # EVALUATE PRODUCTION
        # ----------------------------------------------------

        production_metrics = evaluate_model(
            production_model,
            X_test,
            y_test,
            "production model",
        )

        # ----------------------------------------------------
        # EVALUATE CANDIDATE
        # ----------------------------------------------------

        candidate_metrics = evaluate_model(
            candidate_model,
            X_test,
            y_test,
            "candidate model",
        )

        # ----------------------------------------------------
        # SAVE METRICS
        # ----------------------------------------------------

        save_production_metrics(
            production_metrics
        )

        save_candidate_metrics(
            candidate_metrics
        )

        # ----------------------------------------------------
        # MAKE PROMOTION DECISION
        # ----------------------------------------------------

        status = make_promotion_decision(
            production_metrics,
            candidate_metrics,
        )

        # ----------------------------------------------------
        # FINAL SUMMARY
        # ----------------------------------------------------

        print()
        print("=" * 60)
        print(
            "MODEL PROMOTION PROCESS COMPLETED"
        )
        print("=" * 60)

        print()

        print(
            f"Promotion status: {status}"
        )

        print()

    except Exception as e:

        print()
        print("=" * 60)
        print(
            "MODEL PROMOTION FAILED"
        )
        print("=" * 60)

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