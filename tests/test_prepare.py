"""Tests for the data preparation stage."""

from __future__ import annotations

import pandas as pd

from src.pipeline.prepare import make_data


def test_make_data_shape():
    df = make_data(n_samples=500, n_features=10, seed=42)
    assert df.shape == (500, 11)  # 10 features + target
    assert "target" in df.columns


def test_make_data_binary_target():
    df = make_data(n_samples=500, n_features=10, seed=42)
    assert set(df["target"].unique()).issubset({0, 1})


def test_make_data_deterministic():
    df1 = make_data(n_samples=500, n_features=10, seed=42)
    df2 = make_data(n_samples=500, n_features=10, seed=42)
    pd.testing.assert_frame_equal(df1, df2)


def test_make_data_different_seed():
    df1 = make_data(n_samples=500, n_features=10, seed=42)
    df2 = make_data(n_samples=500, n_features=10, seed=99)
    assert not df1.equals(df2)
