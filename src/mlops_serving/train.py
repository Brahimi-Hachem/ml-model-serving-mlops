"""Train a fraud classifier and log params, metrics and the model to MLflow.

Usage: python -m mlops_serving.train [--data data/raw/creditcard.csv]
Tracking store: local SQLite ./mlflow.db (git-ignored); override with MLFLOW_TRACKING_URI.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

from mlops_serving.features import FEATURES, TARGET

MODEL_NAME = "fraud-classifier"
ALIAS = "champion"
EXPERIMENT = "fraud-serving"
EXPORT_DIR = Path("artifacts/model")


def time_split(df: pd.DataFrame, test_fraction: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by Time so the test set is strictly later than the training set."""
    df = df.sort_values("Time").reset_index(drop=True)
    cut = int(len(df) * (1 - test_fraction))
    return df.iloc[:cut], df.iloc[cut:]


def fit_model(train: pd.DataFrame, params: dict) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(**params)
    model.fit(train[FEATURES], train[TARGET])
    return model


def evaluate(model, test: pd.DataFrame, threshold: float) -> dict[str, float]:
    proba = model.predict_proba(test[FEATURES])[:, 1]
    pred = (proba >= threshold).astype(int)
    y = test[TARGET]
    return {
        "pr_auc": float(average_precision_score(y, proba)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
    }


def train_and_log(df: pd.DataFrame, params: dict, threshold: float = 0.5, register: bool = True):
    """Train and log to the active MLflow store; optionally register and alias the model."""
    train, test = time_split(df)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run() as run:
        mlflow.log_params({**params, "threshold": threshold, "split": "time_80_20"})
        mlflow.log_params({"n_train": len(train), "n_test": len(test)})
        model = fit_model(train, params)
        metrics = evaluate(model, test, threshold)
        mlflow.log_metrics(metrics)
        sample = train[FEATURES].head(5)
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            serialization_format="cloudpickle",
            signature=infer_signature(sample, model.predict(sample)),
            input_example=sample,
            registered_model_name=MODEL_NAME if register else None,
        )
        if register:
            client = MlflowClient()
            client.set_registered_model_alias(MODEL_NAME, ALIAS, info.registered_model_version)
    return run.info.run_id, metrics, model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw/creditcard.csv")
    ap.add_argument("--max-iter", type=int, default=200)
    ap.add_argument("--learning-rate", type=float, default=0.1)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    if not Path(args.data).exists():
        raise SystemExit(f"{args.data} not found. Run: python data/download_data.py")
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
    df = pd.read_csv(args.data)
    params = {"max_iter": args.max_iter, "learning_rate": args.learning_rate, "random_state": 42}
    run_id, metrics, model = train_and_log(df, params, args.threshold)
    # Portable copy for Docker: registry entries in a file store hold host-specific paths.
    EXPORT_DIR.parent.mkdir(parents=True, exist_ok=True)
    mlflow.sklearn.save_model(model, str(EXPORT_DIR), serialization_format="cloudpickle")
    print(f"run_id={run_id}")
    for k, v in metrics.items():
        print(f"{k}={v:.4f}")
    print(f"registered {MODEL_NAME}@{ALIAS}; portable copy in {EXPORT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
