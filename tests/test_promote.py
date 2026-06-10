"""Tests for the promotion gate logic."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch


def _write_fixtures(tmp_path: Path, roc_auc: float, run_id: str = "abc123") -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir(exist_ok=True)
    (metrics_dir / "eval.json").write_text(json.dumps({"roc_auc": roc_auc}))
    (metrics_dir / "run_id.txt").write_text(run_id)


def test_promote_when_no_prod_model(tmp_path):
    """When no prod model exists, promote unconditionally."""
    _write_fixtures(tmp_path, roc_auc=0.85)

    import src.pipeline.promote as pm

    with (
        patch.object(pm, "EVAL_PATH", tmp_path / "metrics" / "eval.json"),
        patch.object(pm, "RUN_ID_PATH", tmp_path / "metrics" / "run_id.txt"),
        patch("src.pipeline.registry.get_prod_metric", return_value=None),
        patch("src.pipeline.registry.register_model", return_value="1"),
        patch("src.pipeline.registry.promote_to_prod") as mock_promote,
    ):
        result = pm.main()

    assert result == 0
    mock_promote.assert_called_once_with("1")


def test_block_when_worse_than_prod(tmp_path):
    """Promotion is blocked when new model is worse than prod."""
    _write_fixtures(tmp_path, roc_auc=0.70)

    import src.pipeline.promote as pm

    with (
        patch.object(pm, "EVAL_PATH", tmp_path / "metrics" / "eval.json"),
        patch.object(pm, "RUN_ID_PATH", tmp_path / "metrics" / "run_id.txt"),
        patch("src.pipeline.registry.get_prod_metric", return_value=0.85),
        patch("src.pipeline.registry.register_model", return_value="2"),
        patch("src.pipeline.registry.promote_to_prod") as mock_promote,
    ):
        result = pm.main()

    assert result == 1
    mock_promote.assert_not_called()


def test_promote_when_better_than_prod(tmp_path):
    """Promotion proceeds when new model strictly beats prod."""
    _write_fixtures(tmp_path, roc_auc=0.92)

    import src.pipeline.promote as pm

    with (
        patch.object(pm, "EVAL_PATH", tmp_path / "metrics" / "eval.json"),
        patch.object(pm, "RUN_ID_PATH", tmp_path / "metrics" / "run_id.txt"),
        patch("src.pipeline.registry.get_prod_metric", return_value=0.85),
        patch("src.pipeline.registry.register_model", return_value="3"),
        patch("src.pipeline.registry.promote_to_prod") as mock_promote,
    ):
        result = pm.main()

    assert result == 0
    mock_promote.assert_called_once_with("3")


def test_missing_eval_json(tmp_path):
    """Returns error when eval.json is missing."""
    import src.pipeline.promote as pm

    missing = tmp_path / "metrics" / "eval.json"
    present = tmp_path / "metrics" / "run_id.txt"
    (tmp_path / "metrics").mkdir()
    present.write_text("xyz")

    with (
        patch.object(pm, "EVAL_PATH", missing),
        patch.object(pm, "RUN_ID_PATH", present),
    ):
        result = pm.main()

    assert result == 1
