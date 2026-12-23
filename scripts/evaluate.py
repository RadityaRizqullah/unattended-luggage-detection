"""CLI entrypoint for config-driven model evaluation."""

from __future__ import annotations

import argparse
import json

from luggage_detector.config import load_config
from luggage_detector.evaluation.evaluator import evaluate_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained unattended luggage detection model.")
    parser.add_argument("--config", type=str, default=None, help="Optional experiment YAML config path.")
    parser.add_argument("--weights", type=str, default=None, help="Optional path to model weights (.pt).")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Config dot-list overrides, e.g. evaluation.split=test",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(config_path=args.config, overrides=args.override)
    metrics = evaluate_model(cfg, weights_path=args.weights)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
