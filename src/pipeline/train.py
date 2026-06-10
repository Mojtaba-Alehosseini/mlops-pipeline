"""Stage 2: train a LightGBM classifier and log to MLflow.

Usage: python src/pipeline/train.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import yaml
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parents[2]
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())
TRAIN_PARAMS = PARAMS["train"]

DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "model.pkl"
METRICS_PATH = ROOT / "metrics" / "train_metrics.json"

EXPERIMENT = "churn-pipeline"


def train() -> dict:
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    mlflow.set_experiment(EXPERIMENT)

    df = pd.read_csv(DATA_DIR / "train.csv")
    feature_cols = [c for c in df.columns if c != "target"]
    X = df[feature_cols].values
    y = df["target"].values

    clf = LGBMClassifier(
        n_estimators=TRAIN_PARAMS["n_estimators"],
        max_depth=TRAIN_PARAMS["max_depth"],
        learning_rate=TRAIN_PARAMS["learning_rate"],
        num_leaves=TRAIN_PARAMS["num_leaves"],
        random_state=TRAIN_PARAMS["random_state"],
        verbose=-1,
    )

    with mlflow.start_run(run_name="train") as run:
        mlflow.log_params(TRAIN_PARAMS)
        clf.fit(X, y)

        prob = clf.predict_proba(X)[:, 1]
        train_auc = float(roc_auc_score(y, prob))
        mlflow.log_metric("train_roc_auc", train_auc)

        # persist run_id so evaluate.py can log to the same run
        run_id = run.info.run_id
        (ROOT / "metrics").mkdir(exist_ok=True)
        (ROOT / "metrics" / "run_id.txt").write_text(run_id)

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({"model": clf, "features": feature_cols}, MODEL_PATH)

    metrics = {"train_roc_auc": round(train_auc, 4), "run_id": run_id}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Train ROC-AUC: {train_auc:.4f}  run_id: {run_id}")
    return metrics


if __name__ == "__main__":
    train()
