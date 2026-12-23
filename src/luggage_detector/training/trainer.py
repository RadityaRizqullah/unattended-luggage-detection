"""Config-driven model training using Ultralytics YOLO / RT-DETR."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from luggage_detector.config import resolve_device, save_config_snapshot
from luggage_detector.evaluation.visualizer import plot_training_curves
from luggage_detector.utils.logging import get_logger
from luggage_detector.utils.reproducibility import set_seed

logger = get_logger(__name__)


def load_ultralytics_model(model_ref: str | Path) -> Any:
    """Load an Ultralytics YOLO or RT-DETR model from architecture name or checkpoint path."""
    ref_str = str(model_ref)
    if "rtdetr" in Path(ref_str).name.lower():
        from ultralytics import RTDETR

        return RTDETR(ref_str)

    from ultralytics import YOLO

    return YOLO(ref_str)


def train_model(cfg: DictConfig) -> dict[str, Any]:
    """Train a detector according to ``cfg`` and save artifacts, logs, and plots.

    Returns:
        Dictionary containing run directory, best weights path, and training summary.
    """
    set_seed(int(cfg.experiment.seed), bool(cfg.experiment.deterministic))

    data_yaml = Path(cfg.dataset.yaml_path)
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"Dataset YAML not found at {data_yaml}. Run dataset preparation first."
        )

    output_root = Path(cfg.experiment.output_dir).resolve()
    exp_name = str(cfg.experiment.name)
    device = resolve_device(str(cfg.training.device))

    model = load_ultralytics_model(cfg.model.architecture)
    aug = cfg.training.augment

    logger.info(
        "Starting training: experiment=%s, arch=%s, epochs=%s, batch=%s, imgsz=%s, device=%s",
        exp_name,
        cfg.model.architecture,
        cfg.training.epochs,
        cfg.training.batch_size,
        cfg.training.imgsz,
        device,
    )

    results = model.train(
        data=str(data_yaml.resolve()),
        project=str(output_root),
        name=exp_name,
        exist_ok=True,
        epochs=int(cfg.training.epochs),
        batch=int(cfg.training.batch_size),
        imgsz=int(cfg.training.imgsz),
        device=device,
        workers=int(cfg.training.workers),
        optimizer=str(cfg.training.optimizer),
        lr0=float(cfg.training.lr0),
        lrf=float(cfg.training.lrf),
        weight_decay=float(cfg.training.weight_decay),
        patience=int(cfg.training.patience),
        amp=bool(cfg.training.amp),
        cache=bool(cfg.training.cache),
        save_period=int(cfg.training.save_period),
        seed=int(cfg.experiment.seed),
        deterministic=bool(cfg.experiment.deterministic),
        pretrained=bool(cfg.model.pretrained),
        hsv_h=float(aug.hsv_h),
        hsv_s=float(aug.hsv_s),
        hsv_v=float(aug.hsv_v),
        degrees=float(aug.degrees),
        translate=float(aug.translate),
        scale=float(aug.scale),
        fliplr=float(aug.fliplr),
        mosaic=float(aug.mosaic),
        mixup=float(aug.mixup),
    )

    save_dir = Path(getattr(results, "save_dir", output_root / exp_name))
    save_config_snapshot(cfg, save_dir / "config_snapshot.yaml")

    best_weights = save_dir / "weights" / "best.pt"
    last_weights = save_dir / "weights" / "last.pt"
    resolved_best = best_weights if best_weights.exists() else last_weights

    results_csv = save_dir / "results.csv"
    curves_plot: Path | None = None
    if results_csv.exists():
        curves_plot = plot_training_curves(results_csv, save_dir / "training_curves.png")

    summary = {
        "experiment_name": exp_name,
        "architecture": str(cfg.model.architecture),
        "run_dir": str(save_dir),
        "best_weights": str(resolved_best) if resolved_best.exists() else "",
        "results_csv": str(results_csv) if results_csv.exists() else "",
        "training_curves_plot": str(curves_plot) if curves_plot else "",
    }
    (save_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Training finished. Artifacts saved to %s", save_dir)
    return summary
