"""MLflow model registry helpers: register and manage aliases (MLflow 2.9+).

Aliases replace the deprecated Staging/Production stages.
"""

from __future__ import annotations

from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

ROOT = Path(__file__).parents[2]
MODEL_NAME = "churn-classifier"
PROD_ALIAS = "prod"


def get_client() -> MlflowClient:
    mlflow.set_tracking_uri((ROOT / "mlruns").as_uri())
    return MlflowClient()


def register_model(run_id: str, metric_value: float) -> str:
    """Register the model from run_id and return the model version string."""
    client = get_client()
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri, MODEL_NAME)
    # tag with the headline metric
    client.set_model_version_tag(MODEL_NAME, mv.version, "roc_auc", str(metric_value))
    print(f"Registered: {MODEL_NAME} v{mv.version}  roc_auc={metric_value}")
    return mv.version


def get_prod_metric(metric_name: str = "roc_auc") -> float | None:
    """Return the metric for the model at alias 'prod', or None if no prod model exists."""
    client = get_client()
    try:
        mv = client.get_model_version_by_alias(MODEL_NAME, PROD_ALIAS)
        tag = mv.tags.get(metric_name)
        return float(tag) if tag is not None else None
    except Exception:
        return None


def promote_to_prod(version: str) -> None:
    """Set the 'prod' alias on version (MLflow 2.9+ aliases API)."""
    client = get_client()
    client.set_registered_model_alias(MODEL_NAME, PROD_ALIAS, version)
    print(f"Promoted: {MODEL_NAME} v{version} -> alias '{PROD_ALIAS}'")
