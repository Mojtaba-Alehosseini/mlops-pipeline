# MLOps Pipeline

Reproducible, end-to-end ML pipeline for a binary classification task.  
DVC orchestrates the three-stage DAG; MLflow tracks experiments and manages the model registry;  
a GitHub Actions CI/CD workflow runs the pipeline on every push to main and promotes the model  
only when it strictly beats the registered production model.

## Key results

| Metric | Value |
|---|---|
| Test ROC-AUC | **0.9243** |
| Test accuracy | **0.829** |
| Test F1 | **0.8278** |
| Test precision | 0.8171 |
| Test recall | 0.8388 |
| Train ROC-AUC | 0.9885 |
| Dataset | 5,000 synthetic samples, 20 features |
| Promotion gate | new AUC ≥ prod AUC or no prod model |

Numbers come from `metrics/eval.json` and `metrics/train_metrics.json`, both committed.

## Architecture

```
params.yaml
    │
    ▼
prepare.py  ──►  data/train.csv
             └►  data/test.csv
                    │
                    ▼
              train.py  ──►  models/model.pkl
                         └►  metrics/train_metrics.json
                         └►  MLflow run + mlruns/
                                    │
                                    ▼
                          evaluate.py  ──►  metrics/eval.json
                                             │
                                             ▼
                                       promote.py  ──►  MLflow model registry
                                                         (alias: "prod")
```

## Stack

Python 3.11 / LightGBM 4.6 / DVC 3.59 / MLflow 2.22 / scikit-learn / Docker / GitHub Actions

## Quickstart

```bash
python -m venv .venv && .venv/Scripts/activate   # Windows
pip install -e .

# Run the full pipeline (DVC resolves stage order automatically)
dvc repro

# Launch the MLflow experiment UI
mlflow ui   # http://localhost:5000

# Promote if the new model beats prod
python src/pipeline/promote.py
```

## Pipeline stages

### prepare.py
Generates a reproducible synthetic classification dataset (`params.yaml: prepare`).  
Splits into train/test CSVs under `data/`.  Output is DVC-tracked; changing any prepare  
param triggers a full re-run of downstream stages.

### train.py
Trains a LightGBM classifier with hyperparams from `params.yaml: train`.  
Logs params, train AUC, and the model artefact to an MLflow run.  
Writes `metrics/run_id.txt` so evaluate.py can append to the same run.

### evaluate.py
Scores the held-out test set, logs metrics to the existing MLflow run, and writes  
`metrics/eval.json`, which is the single source of truth for the promotion gate.

### promote.py
Reads `metrics/eval.json`, registers the model in the MLflow Model Registry, and applies  
the `prod` alias. It uses the MLflow 2.9+ aliases API, not the deprecated Staging/Production  
stage API. Exits 1 when the new model fails to improve on prod, and CI uses that exit code  
to block the pipeline.

## CI/CD

`.github/workflows/ci.yml` runs two jobs:

| Job | Trigger | Steps |
|---|---|---|
| `lint-and-test` | all PRs and pushes | ruff, pytest |
| `pipeline` | push to main/master | `dvc repro` → `promote.py` (exit 1 blocks) |

## Tests

```bash
pytest -q
# 16 passed
```

Three test modules:
- `test_prepare.py` covers data shape, binary target, and determinism
- `test_promote.py` covers the promotion gate logic (no prod model, worse, better, missing file)
- `test_pipeline.py` is the integration test: prepare → train → evaluate, artefacts, predictions

## Params

All hyperparameters live in `params.yaml`; DVC hashes them so any change  
triggers the affected downstream stages.

```yaml
prepare:
  n_samples: 5000
  n_features: 20
  seed: 42
  test_size: 0.20
train:
  n_estimators: 100
  max_depth: 4
  learning_rate: 0.1
  num_leaves: 15
promote:
  metric: roc_auc
  min_improvement: 0.0
```

## Licence

MIT, see [LICENSE](LICENSE).

---

Built by [Mojtaba Alehosseini](https://github.com/Mojtaba-Alehosseini), data scientist.
