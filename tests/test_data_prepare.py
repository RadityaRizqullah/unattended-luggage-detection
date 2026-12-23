"""Unit tests for dataset preparation (YOLO and COCO formats)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from luggage_detector.config import load_config
from luggage_detector.data.prepare import prepare_dataset


def _make_dummy_image(path: Path, size: tuple[int, int] = (64, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_prepare_yolo_dataset_deterministic(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    processed_dir = tmp_path / "processed"
    yaml_path = processed_dir / "dataset.yaml"

    for i in range(10):
        _make_dummy_image(raw_dir / "images" / f"img_{i:02d}.jpg")
        lbl = raw_dir / "labels" / f"img_{i:02d}.txt"
        lbl.parent.mkdir(parents=True, exist_ok=True)
        lbl.write_text("2 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    cfg = load_config(
        overrides=[
            f"dataset.raw_dir={raw_dir.as_posix()}",
            f"dataset.processed_dir={processed_dir.as_posix()}",
            f"dataset.yaml_path={yaml_path.as_posix()}",
            "experiment.seed=123",
        ]
    )
    out_yaml = prepare_dataset(cfg)
    assert out_yaml.exists()

    parsed = yaml.safe_load(out_yaml.read_text(encoding="utf-8"))
    assert parsed["names"] == {0: "person", 1: "luggage", 2: "unattended_luggage"}
    assert (processed_dir / "train" / "images").exists()
    assert (processed_dir / "val" / "images").exists()
    assert (processed_dir / "test" / "images").exists()

    summary = json.loads((processed_dir / "dataset_summary.json").read_text(encoding="utf-8"))
    assert summary["total_images"] == 10


def test_prepare_coco_dataset_conversion(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw_coco"
    processed_dir = tmp_path / "processed_coco"
    yaml_path = processed_dir / "dataset.yaml"

    images_meta = []
    anns_meta = []
    for i in range(4):
        fname = f"frame_{i}.png"
        _make_dummy_image(raw_dir / fname, size=(100, 100))
        images_meta.append({"id": i + 1, "file_name": fname, "width": 100, "height": 100})
        anns_meta.append({"id": i + 1, "image_id": i + 1, "category_id": 2, "bbox": [10, 20, 40, 30]})

    coco = {
        "images": images_meta,
        "annotations": anns_meta,
        "categories": [
            {"id": 0, "name": "person"},
            {"id": 1, "name": "luggage"},
            {"id": 2, "name": "unattended_luggage"},
        ],
    }
    (raw_dir / "_annotations.coco.json").write_text(json.dumps(coco), encoding="utf-8")

    cfg = load_config(
        overrides=[
            f"dataset.raw_dir={raw_dir.as_posix()}",
            f"dataset.processed_dir={processed_dir.as_posix()}",
            f"dataset.yaml_path={yaml_path.as_posix()}",
        ]
    )
    out_yaml = prepare_dataset(cfg)
    assert out_yaml.exists()

    train_lbls = list((processed_dir / "train" / "labels").glob("*.txt"))
    assert len(train_lbls) >= 1
    assert train_lbls[0].read_text(encoding="utf-8").startswith("2 0.300000 0.350000 0.400000 0.300000")
