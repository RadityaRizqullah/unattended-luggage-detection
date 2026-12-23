"""End-to-end smoke test on a tiny synthetic dataset (prepare -> train 1 epoch -> eval -> predict)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from luggage_detector.config import load_config
from luggage_detector.data.prepare import prepare_dataset
from luggage_detector.evaluation.evaluator import evaluate_model
from luggage_detector.inference import LuggagePredictor
from luggage_detector.training.trainer import train_model


def test_end_to_end_smoke(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    yaml_path = processed_dir / "dataset.yaml"
    runs_dir = tmp_path / "runs"

    # Create 6 tiny synthetic images with valid YOLO labels
    for i in range(6):
        img = np.full((128, 128, 3), 120, dtype=np.uint8)
        cv2.rectangle(img, (40, 40), (90, 90), (0, 0, 220), -1)
        img_path = raw_dir / "images" / f"sample_{i}.jpg"
        lbl_path = raw_dir / "labels" / f"sample_{i}.txt"
        img_path.parent.mkdir(parents=True, exist_ok=True)
        lbl_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(img_path), img)
        lbl_path.write_text("2 0.507812 0.507812 0.390625 0.390625\n", encoding="utf-8")

    cfg = load_config(
        overrides=[
            "experiment.name=smoke_test",
            f"experiment.output_dir={runs_dir.as_posix()}",
            f"dataset.raw_dir={raw_dir.as_posix()}",
            f"dataset.processed_dir={processed_dir.as_posix()}",
            f"dataset.yaml_path={yaml_path.as_posix()}",
            "training.epochs=1",
            "training.batch_size=2",
            "training.imgsz=128",
            "training.workers=0",
            "training.amp=false",
            "evaluation.imgsz=128",
            "inference.imgsz=128",
        ]
    )

    prepare_dataset(cfg)
    train_summary = train_model(cfg)
    assert Path(train_summary["run_dir"]).exists()
    assert Path(train_summary["best_weights"]).exists()
    assert Path(train_summary["training_curves_plot"]).exists()

    eval_metrics = evaluate_model(cfg, weights_path=train_summary["best_weights"])
    assert "overall" in eval_metrics
    assert Path(eval_metrics["per_class_plot"]).exists()

    predictor = LuggagePredictor(cfg, weights_path=train_summary["best_weights"])
    test_img = cv2.imread(str(raw_dir / "images" / "sample_0.jpg"))
    annotated, detections = predictor.predict_image(test_img, conf=0.05)
    assert annotated.shape == test_img.shape
    assert isinstance(detections, list)
