"""E0 - Compare five classifiers on the CICIDS2017 test split.

Run from the project root (needs data/processed/cicids2017_processed.parquet):
    python experiments/compare_models.py
    python experiments/compare_models.py --sample 200000     # quick trial run

Uses exactly the same features and the same fixed 80/20 stratified split
(seed 42) as src/models/train.py, so the Random Forest row matches the model
used by the live pipeline. Writes:
    experiments/results/model_comparison.csv
    experiments/results/model_comparison.json

XGBoost is optional here: if it is not installed the script runs the other
four models and tells you to `pip install xgboost`.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models.common import (  # noqa: E402
    load_processed_data,
    prepare_features,
    split_data,
)

SEED = 42


def build_models(y_train):
    """The five classifiers of Section 3.6, with the report's settings."""

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=SEED
            ),
        ),
        "Gaussian Naive Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=SEED
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            random_state=SEED,
            n_jobs=-1,
            class_weight="balanced",
        ),
    }

    try:
        from xgboost import XGBClassifier

        negatives = int((y_train == 0).sum())
        positives = max(int((y_train == 1).sum()), 1)

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.1,
            tree_method="hist",
            scale_pos_weight=negatives / positives,
            n_jobs=-1,
            random_state=SEED,
            eval_metric="logloss",
        )
    except ImportError:
        print("NOTE: xgboost is not installed, so XGBoost is skipped. "
              "Install it with:  pip install xgboost\n")

    return models


def score(model, X_train, y_train, X_test, y_test):
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = model.predict(X_test)
    infer_us = (time.perf_counter() - start) / len(X_test) * 1e6

    probabilities = model.predict_proba(X_test)[:, 1]

    tn, fp, fn, tp = confusion_matrix(y_test, predictions, labels=[0, 1]).ravel()

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "train_seconds": train_seconds,
        "infer_us_per_flow": infer_us,
    }


def main():
    parser = argparse.ArgumentParser(description="E0 classifier comparison")
    parser.add_argument("--sample", type=int, default=0,
                        help="use only this many rows (quick trial run)")
    args = parser.parse_args()

    df = load_processed_data()

    if args.sample and args.sample < len(df):
        df = df.sample(args.sample, random_state=SEED)
        print(f"Using a {args.sample:,}-row sample (NOT for the report).")

    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print(f"Train {len(X_train):,}   Test {len(X_test):,}\n")

    results = {}

    for name, model in build_models(y_train).items():
        print(f"Training {name} ...", flush=True)
        results[name] = score(model, X_train, y_train, X_test, y_test)
        r = results[name]
        print(f"   F1 {r['f1']:.4f}  FPR {r['fpr']:.4f}  "
              f"train {r['train_seconds']:.0f}s\n")

    table = pd.DataFrame(results).T
    table.index.name = "model"

    out_dir = ROOT / "experiments" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    table.to_csv(out_dir / "model_comparison.csv", float_format="%.6f")

    with open(out_dir / "model_comparison.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    print("=" * 78)
    print("TABLE 4.2 (Attack class, fixed 20% test split)")
    print("=" * 78)
    print(table.round(4).to_string())
    print(f"\nSaved: {out_dir / 'model_comparison.csv'}")


if __name__ == "__main__":
    main()