"""Unit tests for configuration loading, merging, overrides, and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from luggage_detector.config import load_config, save_config_snapshot


def test_load_default_config() -> None:
    cfg = load_config()
    assert cfg.experiment.name == "baseline_yolo11n"
    assert list(cfg.dataset.classes) == ["person", "luggage", "unattended_luggage"]
    assert cfg.training.epochs == 50


def test_merge_experiment_and_cli_overrides() -> None:
    cfg = load_config(
        config_path="configs/experiments/yolo11s_accurate.yaml",
        overrides=["training.epochs=12", "inference.conf_threshold=0.4"],
    )
    assert cfg.experiment.name == "yolo11s_accurate"
    assert cfg.model.architecture == "yolo11s.pt"
    assert cfg.training.epochs == 12
    assert cfg.inference.conf_threshold == pytest.approx(0.4)


def test_invalid_split_ratios_raise(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("dataset:\n  split_ratios:\n    train: 0.5\n    val: 0.2\n    test: 0.1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_config(config_path=bad_cfg)


def test_save_config_snapshot(tmp_path: Path) -> None:
    cfg = load_config(overrides=["training.epochs=5"])
    out = save_config_snapshot(cfg, tmp_path / "snapshot.yaml")
    assert out.exists()
    reloaded = load_config(base_config_path=out)
    assert reloaded.training.epochs == 5
