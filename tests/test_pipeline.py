"""End-to-end pipeline stage tests: prepare -> train -> evaluate."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
DATA_DIR = ROOT / "data"
MODEL_PATH = ROOT / "models" / "model.pkl"
EVAL_PATH = ROOT / "metrics" / "eval.json"


@pytest.fixture(scope="module")
def pipeline_outputs():
    """Run prepare->train->evaluate and return paths."""
    from src.pipeline.evaluate import evaluate
    from src.pipeline.prepare import prepare
    from src.pipeline.train import train

    prepare()
    train()
    evaluate()
    return {"data": DATA_DIR, "model": MODEL_PATH, "eval": EVAL_PATH}


def test_train_csv_exists(pipeline_outputs):
    assert (pipeline_outputs["data"] / "train.csv").exists()


def test_test_csv_exists(pipeline_outputs):
    assert (pipeline_outputs["data"] / "test.csv").exists()


def test_model_pkl_exists(pipeline_outputs):
    assert pipeline_outputs["model"].exists()
    assert pipeline_outputs["model"].stat().st_size > 0


def test_eval_json_has_roc_auc(pipeline_outputs):
    metrics = json.loads(pipeline_outputs["eval"].read_text())
    assert "roc_auc" in metrics
    assert 0.5 < metrics["roc_auc"] <= 1.0


def test_eval_json_has_accuracy(pipeline_outputs):
    metrics = json.loads(pipeline_outputs["eval"].read_text())
    assert "accuracy" in metrics
    assert 0.5 < metrics["accuracy"] <= 1.0


def test_eval_json_has_f1(pipeline_outputs):
    metrics = json.loads(pipeline_outputs["eval"].read_text())
    assert "f1" in metrics
    assert 0.0 <= metrics["f1"] <= 1.0


def test_eval_json_has_precision_and_recall(pipeline_outputs):
    metrics = json.loads(pipeline_outputs["eval"].read_text())
    assert "precision" in metrics
    assert "recall" in metrics
    assert 0.0 <= metrics["precision"] <= 1.0
    assert 0.0 <= metrics["recall"] <= 1.0


def test_model_prediction(pipeline_outputs):
    """Model loads and produces predictions."""
    import joblib
    import pandas as pd

    bundle = joblib.load(pipeline_outputs["model"])
    clf = bundle["model"]
    features = bundle["features"]
    df = pd.read_csv(pipeline_outputs["data"] / "test.csv")
    X = df[features].values[:5]
    prob = clf.predict_proba(X)[:, 1]
    assert len(prob) == 5
    assert all(0.0 <= p <= 1.0 for p in prob)
