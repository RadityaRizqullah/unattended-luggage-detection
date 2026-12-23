"""Unit tests for evaluation metric extraction."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from luggage_detector.config import load_config
from luggage_detector.evaluation import evaluator


def test_evaluate_model_handles_multiclass_numpy_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_yaml = tmp_path / "dataset.yaml"
    data_yaml.write_text("path: .\ntrain: train\nval: val\nnames: {0: person, 1: luggage, 2: unattended_luggage}\n")
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake")

    fake_box = SimpleNamespace(
        mp=0.887,
        mr=0.825,
        map50=0.822,
        map=0.646,
        ap50=np.array([0.912, 0.651, 0.902]),
        ap=np.array([0.708, 0.467, 0.763]),
        p=np.array([0.940, 0.863, 0.857]),
        r=np.array([0.898, 0.626, 0.950]),
    )
    fake_val_results = SimpleNamespace(
        box=fake_box,
        names={0: "person", 1: "luggage", 2: "unattended_luggage"},
        save_dir=tmp_path / "runs" / "test_exp" / "eval" / "val",
    )

    class FakeModel:
        def val(self, **kwargs: object) -> SimpleNamespace:
            return fake_val_results

    monkeypatch.setattr(evaluator, "load_ultralytics_model", lambda _: FakeModel())

    cfg = load_config(
        overrides=[
            "experiment.name=test_exp",
            f"experiment.output_dir={(tmp_path / 'runs').as_posix()}",
            f"dataset.yaml_path={data_yaml.as_posix()}",
        ]
    )

    metrics = evaluator.evaluate_model(cfg, weights_path=weights)
    assert metrics["overall"]["map50"] == pytest.approx(0.822)
    assert metrics["per_class"]["person"]["ap50"] == pytest.approx(0.912)
    assert metrics["per_class"]["luggage"]["recall"] == pytest.approx(0.626)
    assert metrics["per_class"]["unattended_luggage"]["ap50_95"] == pytest.approx(0.763)
    assert Path(metrics["per_class_plot"]).exists()
