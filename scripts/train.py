"""CLI entrypoint for config-driven model training."""

from __future__ import annotations

import argparse
import json

from luggage_detector.config import load_config
from luggage_detector.training.trainer import train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an unattended luggage detection model.")
    parser.add_argument("--config", type=str, default=None, help="Optional experiment YAML config path.")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Config dot-list overrides, e.g. training.epochs=30 training.batch_size=8",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(config_path=args.config, overrides=args.override)
    summary = train_model(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
