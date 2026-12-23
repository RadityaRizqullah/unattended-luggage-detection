"""Configuration loading, merging, validation, and snapshot utilities."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


def load_config(
    config_path: str | Path | None = None,
    overrides: Iterable[str] | None = None,
    base_config_path: str | Path = DEFAULT_CONFIG_PATH,
) -> DictConfig:
    """Load base configuration, merge an optional experiment config and CLI overrides.

    Args:
        config_path: Optional path to an experiment YAML file whose keys override the base config.
        overrides: Optional iterable of OmegaConf dot-list strings (e.g., ``["training.epochs=10"]``).
        base_config_path: Path to the base default configuration file.

    Returns:
        Merged and validated ``DictConfig``.
    """
    base_path = Path(base_config_path)
    if not base_path.exists():
        raise FileNotFoundError(f"Base config file not found: {base_path}")

    cfg = OmegaConf.load(base_path)

    if config_path is not None:
        exp_path = Path(config_path)
        if not exp_path.exists():
            raise FileNotFoundError(f"Experiment config file not found: {exp_path}")
        if exp_path.resolve() != base_path.resolve():
            exp_cfg = OmegaConf.load(exp_path)
            cfg = OmegaConf.merge(cfg, exp_cfg)

    if overrides:
        override_list = [item for item in overrides if item and item.strip()]
        if override_list:
            cli_cfg = OmegaConf.from_dotlist(override_list)
            cfg = OmegaConf.merge(cfg, cli_cfg)

    if not isinstance(cfg, DictConfig):
        raise TypeError("Merged configuration must be a DictConfig.")

    validate_config(cfg)
    return cfg


def validate_config(cfg: DictConfig) -> None:
    """Validate critical configuration constraints."""
    ratios = cfg.dataset.split_ratios
    total_ratio = float(ratios.train) + float(ratios.val) + float(ratios.test)
    if abs(total_ratio - 1.0) > 1e-4:
        raise ValueError(
            f"dataset.split_ratios must sum to 1.0, got {total_ratio:.4f} "
            f"(train={ratios.train}, val={ratios.val}, test={ratios.test})."
        )

    if int(cfg.training.epochs) < 1:
        raise ValueError(f"training.epochs must be >= 1, got {cfg.training.epochs}")

    if int(cfg.training.imgsz) < 32:
        raise ValueError(f"training.imgsz must be >= 32, got {cfg.training.imgsz}")

    for name, val in [
        ("evaluation.conf_threshold", cfg.evaluation.conf_threshold),
        ("evaluation.iou_threshold", cfg.evaluation.iou_threshold),
        ("inference.conf_threshold", cfg.inference.conf_threshold),
        ("inference.iou_threshold", cfg.inference.iou_threshold),
    ]:
        if not (0.0 < float(val) <= 1.0):
            raise ValueError(f"{name} must be in (0.0, 1.0], got {val}")


def save_config_snapshot(cfg: DictConfig, output_path: str | Path) -> Path:
    """Persist the resolved configuration to disk for reproducibility."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(cfg, target)
    return target


def resolve_device(device_setting: str) -> str:
    """Resolve 'auto' device setting to CUDA device '0' if available, else 'cpu'."""
    if str(device_setting).lower() != "auto":
        return str(device_setting)
    try:
        import torch

        return "0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
