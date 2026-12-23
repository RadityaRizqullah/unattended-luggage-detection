"""CLI entrypoint for running image or video inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from luggage_detector.config import load_config
from luggage_detector.inference import LuggagePredictor

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run unattended luggage inference on an image or video.")
    parser.add_argument("--source", type=str, required=True, help="Path to input image or video.")
    parser.add_argument("--output", type=str, default=None, help="Output file path.")
    parser.add_argument("--config", type=str, default=None, help="Optional experiment YAML config path.")
    parser.add_argument("--weights", type=str, default=None, help="Optional path to model weights (.pt).")
    parser.add_argument(
        "--override",
        nargs="*",
        default=[],
        help="Config dot-list overrides, e.g. inference.conf_threshold=0.35",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(config_path=args.config, overrides=args.override)
    predictor = LuggagePredictor(cfg, weights_path=args.weights)

    src = Path(args.source)
    if not src.exists():
        raise FileNotFoundError(f"Source file not found: {src}")

    if src.suffix.lower() in IMAGE_EXTENSIONS:
        img = cv2.imread(str(src))
        if img is None:
            raise RuntimeError(f"Failed to read image: {src}")
        annotated, detections = predictor.predict_image(img)
        out = Path(args.output) if args.output else src.with_name(f"{src.stem}_pred{src.suffix}")
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), annotated)
        print(json.dumps({"output_image": str(out), "detections": detections}, indent=2))
    else:
        out = Path(args.output) if args.output else src.with_name(f"{src.stem}_pred.mp4")
        summary = predictor.predict_video(src, out)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
