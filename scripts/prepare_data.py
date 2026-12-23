"""CLI entrypoint to download and prepare the Kaggle dataset."""

from __future__ import annotations

import argparse

from luggage_detector.config import load_config
from luggage_detector.data import download_kaggle_dataset, prepare_dataset
from luggage_detector.utils.reproducibility import set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare the Unattended Luggage dataset.")
    parser.add_argument("--config", type=str, default=None, help="Optional experiment YAML config path.")
    parser.add_argument("--skip-download", action="store_true", help="Skip Kaggle download and use existing data/raw.")
    parser.add_argument("--force-download", action="store_true", help="Force re-download from Kaggle.")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Config dot-list overrides, e.g. dataset.split_ratios.train=0.8",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(config_path=args.config, overrides=args.override)
    set_seed(int(cfg.experiment.seed), bool(cfg.experiment.deterministic))

    if not args.skip_download:
        download_kaggle_dataset(
            kaggle_handle=str(cfg.dataset.kaggle_handle),
            raw_dir=str(cfg.dataset.raw_dir),
            force=args.force_download,
        )

    yaml_path = prepare_dataset(cfg)
    print(f"Dataset prepared successfully: {yaml_path}")


if __name__ == "__main__":
    main()
