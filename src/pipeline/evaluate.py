"""Stage 3: evaluate model on test set and log to MLflow.

Usage: python src/pipeline/evaluate.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).parents[2]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "model.pkl"
METRICS_PATH = ROOT / "metrics" / "eval.json"

EXPERIMENT = "churn-pipeline"


def evaluate() -> dict:
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())

    bundle = joblib.load(MODEL_PATH)
    clf = bundle["model"]
    feature_cols = bundle["features"]

    df = pd.read_csv(DATA_DIR / "test.csv")
    X = df[feature_cols].values
    y = df["target"].values

    prob = clf.predict_proba(X)[:, 1]
    pred = (prob >= 0.5).astype(int)
    roc_auc = float(roc_auc_score(y, prob))
    accuracy = float(accuracy_score(y, pred))
    f1 = float(f1_score(y, pred, zero_division=0))
    precision = float(precision_score(y, pred, zero_division=0))
    recall = float(recall_score(y, pred, zero_division=0))

    metrics = {
        "roc_auc": round(roc_auc, 4),
        "accuracy": round(accuracy, 4),
        "f1": round(f1, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }

    # log to the same MLflow run as train.py
    run_id_path = ROOT / "metrics" / "run_id.txt"
    if run_id_path.exists():
        run_id = run_id_path.read_text().strip()
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(clf, artifact_path="model")

    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Test  ROC-AUC={roc_auc:.4f}  acc={accuracy:.4f}  F1={f1:.4f}  P={precision:.4f}  R={recall:.4f}")
    return metrics


if __name__ == "__main__":
    evaluate()
