"""Stage 1: generate synthetic binary-classification data and split train/test.

Usage: python src/pipeline/prepare.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).parents[2]
PARAMS = yaml.safe_load((ROOT / "params.yaml").read_text())["prepare"]

DATA_DIR = ROOT / "data"


def make_data(n_samples: int, n_features: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_samples, n_features)).astype(np.float32)
    w = rng.standard_normal(n_features // 2)
    logit = X[:, : n_features // 2] @ w
    prob = 1.0 / (1.0 + np.exp(-logit))
    y = (rng.uniform(size=n_samples) < prob).astype(int)
    cols = [f"f{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y
    return df


def prepare() -> None:
    df = make_data(
        n_samples=PARAMS["n_samples"],
        n_features=PARAMS["n_features"],
        seed=PARAMS["seed"],
    )
    test_size = PARAMS["test_size"]
    n_test = int(len(df) * test_size)
    train = df.iloc[n_test:].reset_index(drop=True)
    test = df.iloc[:n_test].reset_index(drop=True)
    DATA_DIR.mkdir(exist_ok=True)
    train.to_csv(DATA_DIR / "train.csv", index=False)
    test.to_csv(DATA_DIR / "test.csv", index=False)
    print(f"Prepared: train={len(train)} rows  test={len(test)} rows  features={PARAMS['n_features']}")


if __name__ == "__main__":
    prepare()
