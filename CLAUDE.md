# Project: Reproducible MLOps pipeline

## What this is
DVC-versioned pipeline (prepare -> train -> evaluate), MLflow experiment tracking + model registry,
Docker, and a GitHub Actions CI/CD that lints/tests, runs the pipeline, and promotes a model ONLY
if it beats the registered production model.

## Stack
Python 3.11 / DVC 3.59 / MLflow 2.22 / LightGBM 4.6 / Docker / GitHub Actions / pytest / ruff.

## Commands
- Run pipeline:  `dvc repro`
- MLflow UI:     `mlflow ui` (open http://localhost:5000)
- Promote:       `python src/pipeline/promote.py`
- Tests:         `pytest -q`
- Lint:          `ruff check .`

## Conventions
- Hyperparams in params.yaml (DVC-tracked) — never hard-code in Python.
- MLflow 2.9+ aliases API: use `set_registered_model_alias()` not the deprecated stage API.
- Promotion gate: CI exits non-zero if new ROC-AUC < prod ROC-AUC.
- Data is gitignored (DVC-managed); models/ and metrics/ are committed.

## Done per step
Verify command passes -> commit.
