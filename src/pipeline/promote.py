"""Promotion gate: register the new model and promote only if it beats prod.

Usage: python src/pipeline/promote.py
Exit 0 = promoted.  Exit 1 = blocked (new model is worse than prod).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).parents[2]
EVAL_PATH = ROOT / "metrics" / "eval.json"
RUN_ID_PATH = ROOT / "metrics" / "run_id.txt"
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())["promote"]


def main() -> int:
    if not EVAL_PATH.exists():
        print("ERROR: metrics/eval.json not found — run evaluate.py first")
        return 1
    if not RUN_ID_PATH.exists():
        print("ERROR: metrics/run_id.txt not found — run train.py first")
        return 1

    from src.pipeline.registry import get_prod_metric, promote_to_prod, register_model

    run_id = RUN_ID_PATH.read_text().strip()
    eval_metrics = json.loads(EVAL_PATH.read_text())
    metric_name = PARAMS["metric"]
    new_val = eval_metrics[metric_name]
    min_improvement = PARAMS["min_improvement"]

    prod_val = get_prod_metric(metric_name)
    version = register_model(run_id, new_val)

    if prod_val is None:
        print(f"No prod model yet — promoting v{version} unconditionally ({metric_name}={new_val})")
        promote_to_prod(version)
        return 0

    threshold = prod_val + min_improvement
    print(f"Promotion check: new {metric_name}={new_val:.4f}  prod={prod_val:.4f}  threshold={threshold:.4f}")
    if new_val >= threshold:
        promote_to_prod(version)
        print("PROMOTED")
        return 0
    else:
        print(f"BLOCKED: new model ({new_val:.4f}) did not improve prod ({prod_val:.4f})")
        return 1


if __name__ == "__main__":
    sys.exit(main())
