"""Promotion gate: decide whether the candidate replaces production.

Both models are scored on the SAME fixed holdout (see common.py). The
candidate is promoted only if ALL of these hold:

  1. It uses exactly the same feature names as production.
  2. F1 improves by at least MIN_F1_IMPROVEMENT.
  3. Recall drops by no more than MAX_RECALL_DROP (missed attacks matter).
  4. False positive rate rises by no more than MAX_FPR_INCREASE.

Production is backed up (timestamped) before it is replaced, and the
replacement is atomic. Result is written to models/promotion_log.json.

Exit code: 0 when a decision was made (PROMOTED or NOT_PROMOTED),
           1 when the gate could not run (missing files, errors).
"""

import os
import shutil
import sys
import traceback
from datetime import datetime

import joblib

from src.models.common import (
    CANDIDATE_METRICS_PATH,
    CANDIDATE_MODEL_PATH,
    MODEL_DIR,
    PRODUCTION_METRICS_PATH,
    PRODUCTION_MODEL_PATH,
    PROMOTION_LOG_PATH,
    evaluate,
    load_processed_data,
    prepare_features,
    print_metrics,
    split_data,
    write_json,
)


MIN_F1_IMPROVEMENT = 0.0001
MAX_RECALL_DROP = 0.001
MAX_FPR_INCREASE = 0.0005


def decide(production, candidate, same_features):
    """Return (promote: bool, reasons: list[str])."""

    reasons = []

    if not same_features:
        reasons.append("Candidate and production use different feature names.")

    f1_gain = candidate["f1"] - production["f1"]
    recall_change = candidate["recall"] - production["recall"]
    fpr_change = (
        candidate["false_positive_rate"] - production["false_positive_rate"]
    )

    if f1_gain < MIN_F1_IMPROVEMENT:
        reasons.append(
            f"F1 gain {f1_gain:+.6f} is below the required "
            f"{MIN_F1_IMPROVEMENT:.6f}."
        )

    if recall_change < -MAX_RECALL_DROP:
        reasons.append(
            f"Recall dropped by {-recall_change:.6f} "
            f"(allowed {MAX_RECALL_DROP:.6f})."
        )

    if fpr_change > MAX_FPR_INCREASE:
        reasons.append(
            f"False positive rate rose by {fpr_change:.6f} "
            f"(allowed {MAX_FPR_INCREASE:.6f})."
        )

    return len(reasons) == 0, reasons


def promote_candidate():
    """Back up production, then atomically replace it with the candidate."""

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = MODEL_DIR / f"nids_random_forest_backup_{stamp}.joblib"

    shutil.copy2(PRODUCTION_MODEL_PATH, backup_path)

    temp_path = PRODUCTION_MODEL_PATH.with_suffix(".joblib.tmp")
    shutil.copy2(CANDIDATE_MODEL_PATH, temp_path)
    os.replace(temp_path, PRODUCTION_MODEL_PATH)

    return backup_path


def run():
    print("=" * 60)
    print("NIDS MLOps MODEL PROMOTION GATE")
    print("=" * 60)

    for path in (PRODUCTION_MODEL_PATH, CANDIDATE_MODEL_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

    df = load_processed_data()
    X, y = prepare_features(df)
    _, X_test, _, y_test = split_data(X, y)

    production_model = joblib.load(PRODUCTION_MODEL_PATH)
    candidate_model = joblib.load(CANDIDATE_MODEL_PATH)

    same_features = list(production_model.feature_names_in_) == list(
        candidate_model.feature_names_in_
    )

    production = evaluate(production_model, X_test, y_test)
    candidate = evaluate(candidate_model, X_test, y_test)

    print_metrics("PRODUCTION MODEL (fixed holdout)", production)
    print_metrics("CANDIDATE MODEL (fixed holdout)", candidate)

    write_json(PRODUCTION_METRICS_PATH, production)
    write_json(CANDIDATE_METRICS_PATH, {
        **candidate,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    })

    promote, reasons = decide(production, candidate, same_features)

    backup_path = None

    print()
    print("=" * 60)
    print("PROMOTION DECISION")
    print("=" * 60)

    if promote:
        backup_path = promote_candidate()
        status = "PROMOTED"
        print("Candidate passed every check and is now the production model.")
        print(f"Previous production model backed up to: {backup_path}")
        print("Restart src.live.nids so live capture loads the new model.")
    else:
        status = "NOT_PROMOTED"
        print("Candidate rejected. Production model unchanged.")
        for reason in reasons:
            print(f" - {reason}")

    write_json(PROMOTION_LOG_PATH, {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "promotion_status": status,
        "reasons": reasons,
        "thresholds": {
            "min_f1_improvement": MIN_F1_IMPROVEMENT,
            "max_recall_drop": MAX_RECALL_DROP,
            "max_fpr_increase": MAX_FPR_INCREASE,
        },
        "production": production,
        "candidate": candidate,
        "f1_improvement": candidate["f1"] - production["f1"],
        "backup_model": str(backup_path) if backup_path else None,
    })

    print(f"Promotion log saved: {PROMOTION_LOG_PATH}")
    return status


def main():
    try:
        run()
    except Exception as error:
        print()
        print("=" * 60)
        print("MODEL PROMOTION FAILED")
        print("=" * 60)
        print(f"{type(error).__name__}: {error}")
        traceback.print_exc()
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())