"""Model evaluation and metric extraction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omegaconf import DictConfig

from luggage_detector.config import resolve_device
from luggage_detector.evaluation.visualizer import plot_evaluation_metrics
from luggage_detector.training.trainer import load_ultralytics_model
from luggage_detector.utils.logging import get_logger

logger = get_logger(__name__)


def resolve_weights_path(cfg: DictConfig, explicit_weights: str | Path | None = None) -> Path:
    """Resolve model weights from explicit arg, config, latest trained best.pt, or base arch."""
    candidates: list[str] = []
    if explicit_weights:
        candidates.append(str(explicit_weights))
    if cfg.inference.weights:
        candidates.append(str(cfg.inference.weights))

    for cand in candidates:
        p = Path(cand)
        if p.exists():
            return p

    output_root = Path(cfg.experiment.output_dir)
    exp_best = output_root / str(cfg.experiment.name) / "weights" / "best.pt"
    if exp_best.exists():
        return exp_best

    if output_root.exists():
        bests = sorted(output_root.rglob("best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
        if bests:
            return bests[0]

    return Path(str(cfg.model.architecture))


def evaluate_model(
    cfg: DictConfig,
    weights_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate a trained model on the configured dataset split and save metrics + plots."""
    data_yaml = Path(cfg.dataset.yaml_path)
    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found at {data_yaml}. Run dataset preparation first.")

    weights = resolve_weights_path(cfg, weights_path)
    device = resolve_device(str(cfg.training.device))
    split = str(cfg.evaluation.split)
    output_dir = Path(cfg.experiment.output_dir).resolve() / str(cfg.experiment.name) / "eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Evaluating weights=%s on split=%s", weights, split)
    model = load_ultralytics_model(weights)
    val_results = model.val(
        data=str(data_yaml.resolve()),
        split=split,
        imgsz=int(cfg.evaluation.imgsz),
        conf=float(cfg.evaluation.conf_threshold),
        iou=float(cfg.evaluation.iou_threshold),
        plots=bool(cfg.evaluation.plots),
        device=device,
        project=str(output_dir),
        name=split,
        exist_ok=True,
    )

    def _to_float_list(value: Any) -> list[float]:
        if value is None:
            return []
        return [float(x) for x in value]

    def _to_float(value: Any) -> float:
        return 0.0 if value is None else float(value)

    box = getattr(val_results, "box", None)
    precision = _to_float(getattr(box, "mp", None))
    recall = _to_float(getattr(box, "mr", None))
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    names = getattr(val_results, "names", None)
    if not names:
        names = {i: str(c) for i, c in enumerate(cfg.dataset.classes)}
    per_class: dict[str, dict[str, float]] = {}
    ap50_list = _to_float_list(getattr(box, "ap50", None))
    ap_list = _to_float_list(getattr(box, "ap", None))
    p_list = _to_float_list(getattr(box, "p", None))
    r_list = _to_float_list(getattr(box, "r", None))

    for idx, cls_name in names.items():
        i = int(idx)
        per_class[str(cls_name)] = {
            "ap50": ap50_list[i] if i < len(ap50_list) else 0.0,
            "ap50_95": ap_list[i] if i < len(ap_list) else 0.0,
            "precision": p_list[i] if i < len(p_list) else 0.0,
            "recall": r_list[i] if i < len(r_list) else 0.0,
        }

    metrics: dict[str, Any] = {
        "weights": str(weights),
        "split": split,
        "overall": {
            "map50": _to_float(getattr(box, "map50", None)),
            "map50_95": _to_float(getattr(box, "map", None)),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        },
        "per_class": per_class,
        "eval_dir": str(getattr(val_results, "save_dir", output_dir / split)),
    }

    metrics_path = output_dir / f"eval_metrics_{split}.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    plot_path = plot_evaluation_metrics(metrics, output_dir / f"eval_per_class_{split}.png")
    metrics["per_class_plot"] = str(plot_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    logger.info(
        "Evaluation complete (%s): mAP50=%.4f, mAP50-95=%.4f, P=%.4f, R=%.4f",
        split,
        metrics["overall"]["map50"],
        metrics["overall"]["map50_95"],
        precision,
        recall,
    )
    return metrics
