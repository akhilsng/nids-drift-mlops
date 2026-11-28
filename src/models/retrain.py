"""Train a CANDIDATE model. Never touches the production model.

Usage:
    python -m src.models.retrain
    python -m src.models.retrain --n-estimators 300 --seed 11
    python -m src.models.retrain --feedback data/feedback/labelled_flows.csv

The candidate is a "challenger": different hyperparameters (and optionally
extra analyst-labelled flows added to the TRAINING set only). It is judged
later by promote.py on the same fixed holdout as the production model.

Exit code: 0 on success, 1 on any failure.
"""

import argparse
import os
import sys
import traceback
from datetime import datetime

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.models.common import (
    CANDIDATE_METRICS_PATH,
    CANDIDATE_MODEL_PATH,
    FEEDBACK_PATH,
    MODEL_DIR,
    SPLIT_SEED,
    TEST_SIZE,
    evaluate,
    load_feedback,
    load_processed_data,
    prepare_features,
    print_metrics,
    split_data,
    write_json,
)


DEFAULT_N_ESTIMATORS = 200
DEFAULT_SEED = 7


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train a candidate NIDS model.")
    parser.add_argument("--n-estimators", type=int, default=DEFAULT_N_ESTIMATORS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--feedback", default=str(FEEDBACK_PATH))
    return parser.parse_args(argv)


def train_candidate(X_train, y_train, n_estimators, seed):
    print()
    print(f"Training candidate Random Forest ({n_estimators} trees)...")

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=seed,
        n_jobs=-1,
        class_weight="balanced_subsample",
    )

    model.fit(X_train, y_train)
    return model


def run(args):
    print("=" * 60)
    print("NIDS MLOps CANDIDATE MODEL RETRAINING")
    print("=" * 60)

    df = load_processed_data()
    X, y = prepare_features(df)

    # Same fixed holdout as production. Candidate never trains on it.
    X_train, X_test, y_train, y_test = split_data(X, y)

    feedback_rows = 0
    feedback = load_feedback(list(X.columns), path=args.feedback)

    if feedback is None:
        print()
        print(f"No feedback file at {args.feedback}; using dataset only.")
    else:
        X_fb, y_fb = feedback
        feedback_rows = len(X_fb)
        X_train = pd.concat([X_train, X_fb], ignore_index=True)
        y_train = pd.concat([y_train, y_fb], ignore_index=True)
        print()
        print(f"Added {feedback_rows:,} labelled feedback flows to training.")

    print(f"Training rows: {len(X_train):,}   Holdout rows: {len(X_test):,}")

    model = train_candidate(X_train, y_train, args.n_estimators, args.seed)

    metrics = evaluate(model, X_test, y_test)
    print_metrics("CANDIDATE MODEL EVALUATION (fixed holdout)", metrics)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    temp_model = CANDIDATE_MODEL_PATH.with_suffix(".joblib.tmp")
    joblib.dump(model, temp_model)
    os.replace(temp_model, CANDIDATE_MODEL_PATH)

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_type": "RandomForestClassifier",
        "n_estimators": args.n_estimators,
        "random_state": args.seed,
        "class_weight": "balanced_subsample",
        "holdout_split_seed": SPLIT_SEED,
        "holdout_fraction": TEST_SIZE,
        "training_rows": int(len(X_train)),
        "feedback_rows": int(feedback_rows),
        "feature_count": int(X.shape[1]),
        **metrics,
    }

    write_json(CANDIDATE_METRICS_PATH, record)

    print()
    print(f"Candidate model saved   : {CANDIDATE_MODEL_PATH}")
    print(f"Candidate metrics saved : {CANDIDATE_METRICS_PATH}")
    print("Candidate has NOT been promoted. Run src.models.promote next.")


def main(argv=None):
    try:
        run(parse_args(argv))
    except Exception as error:
        print()
        print("=" * 60)
        print("CANDIDATE RETRAINING FAILED")
        print("=" * 60)
        print(f"{type(error).__name__}: {error}")
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())