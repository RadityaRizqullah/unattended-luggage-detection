"""Image and video inference pipeline using trained Ultralytics models."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from omegaconf import DictConfig

from luggage_detector.config import resolve_device
from luggage_detector.evaluation.evaluator import resolve_weights_path
from luggage_detector.inference.tracker import UnattendedPersistenceTracker
from luggage_detector.training.trainer import load_ultralytics_model
from luggage_detector.utils.logging import get_logger

logger = get_logger(__name__)

# BGR colors for OpenCV drawing
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "person": (235, 160, 40),
    "luggage": (60, 180, 75),
    "unattended_luggage": (0, 0, 230),
}
PENDING_ALERT_COLOR = (0, 165, 255)  # Orange for unconfirmed alert in video


def _draw_detection(
    frame: np.ndarray,
    box: list[float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    x1, y1, x2, y2 = [round(v) for v in box]
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    y_top = max(0, y1 - th - 8)
    cv2.rectangle(frame, (x1, y_top), (x1 + tw + 8, y_top + th + 8), color, -1)
    cv2.putText(
        frame,
        label,
        (x1 + 4, y_top + th + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


class LuggagePredictor:
    """High-level image and video predictor driven by project configuration."""

    def __init__(self, cfg: DictConfig, weights_path: str | Path | None = None) -> None:
        self.cfg = cfg
        self.weights = resolve_weights_path(cfg, weights_path)
        self.device = resolve_device(str(cfg.training.device))
        self.model = load_ultralytics_model(self.weights)
        self.alert_class = str(cfg.inference.alert_class)
        logger.info("Loaded inference model from %s (device=%s)", self.weights, self.device)

    def predict_image(
        self,
        image_bgr: np.ndarray,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
    ) -> tuple[np.ndarray, list[dict[str, Any]]]:
        """Run detection on a single BGR image and return annotated image + detections."""
        conf_val = float(conf if conf is not None else self.cfg.inference.conf_threshold)
        iou_val = float(iou if iou is not None else self.cfg.inference.iou_threshold)
        imgsz_val = int(imgsz if imgsz is not None else self.cfg.inference.imgsz)

        results = self.model.predict(
            source=image_bgr,
            conf=conf_val,
            iou=iou_val,
            imgsz=imgsz_val,
            max_det=int(self.cfg.inference.max_det),
            device=self.device,
            verbose=False,
        )

        annotated = image_bgr.copy()
        detections: list[dict[str, Any]] = []
        if not results:
            return annotated, detections

        res = results[0]
        names = res.names or {}
        boxes = res.boxes
        if boxes is None:
            return annotated, detections

        for i in range(len(boxes)):
            xyxy = boxes.xyxy[i].tolist()
            score = float(boxes.conf[i].item())
            cls_id = int(boxes.cls[i].item())
            cls_name = str(names.get(cls_id, f"class_{cls_id}"))
            is_alert = cls_name == self.alert_class
            color = CLASS_COLORS.get(cls_name, (200, 200, 200))
            prefix = "[ALERT] " if is_alert else ""
            _draw_detection(annotated, xyxy, f"{prefix}{cls_name} {score:.2f}", color)
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": cls_name,
                    "confidence": score,
                    "bbox_xyxy": [round(v, 2) for v in xyxy],
                    "is_alert": is_alert,
                }
            )

        return annotated, detections

    def predict_video(
        self,
        input_path: str | Path,
        output_path: str | Path,
        conf: float | None = None,
        iou: float | None = None,
        imgsz: int | None = None,
        tracking_enabled: bool | None = None,
        min_persistence_frames: int | None = None,
        min_persistence_seconds: float | None = None,
        max_frames: int | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> dict[str, Any]:
        """Run detection (and optional ByteTrack persistence filtering) on a video file."""
        in_path = Path(input_path)
        out_path = Path(output_path)
        if not in_path.exists():
            raise FileNotFoundError(f"Input video not found: {in_path}")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(in_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {in_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        frame_limit = int(max_frames if max_frames is not None else self.cfg.ui.max_video_frames)
        if frame_limit > 0 and total_frames > 0:
            total_to_process = min(total_frames, frame_limit)
        else:
            total_to_process = total_frames

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Failed to open VideoWriter for {out_path}")

        conf_val = float(conf if conf is not None else self.cfg.inference.conf_threshold)
        iou_val = float(iou if iou is not None else self.cfg.inference.iou_threshold)
        imgsz_val = int(imgsz if imgsz is not None else self.cfg.inference.imgsz)
        use_tracking = bool(
            tracking_enabled if tracking_enabled is not None else self.cfg.tracking.enabled
        )

        tracker = UnattendedPersistenceTracker(
            min_persistence_frames=int(
                min_persistence_frames
                if min_persistence_frames is not None
                else self.cfg.tracking.min_persistence_frames
            ),
            min_persistence_seconds=float(
                min_persistence_seconds
                if min_persistence_seconds is not None
                else self.cfg.tracking.min_persistence_seconds
            ),
            max_disappeared_frames=int(self.cfg.tracking.max_disappeared_frames),
            fps=fps,
        )

        frame_idx = 0
        total_alerts_confirmed = 0
        confirmed_track_ids: set[int] = set()
        class_totals: dict[str, int] = {}

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_limit > 0 and frame_idx >= frame_limit:
                    break

                if use_tracking:
                    results = self.model.track(
                        source=frame,
                        persist=True,
                        tracker=str(self.cfg.tracking.tracker_type),
                        conf=conf_val,
                        iou=iou_val,
                        imgsz=imgsz_val,
                        max_det=int(self.cfg.inference.max_det),
                        device=self.device,
                        verbose=False,
                    )
                else:
                    results = self.model.predict(
                        source=frame,
                        conf=conf_val,
                        iou=iou_val,
                        imgsz=imgsz_val,
                        max_det=int(self.cfg.inference.max_det),
                        device=self.device,
                        verbose=False,
                    )

                annotated = frame.copy()
                if results and results[0].boxes is not None:
                    res = results[0]
                    names = res.names or {}
                    boxes = res.boxes
                    track_ids = (
                        [int(t) for t in boxes.id.tolist()]
                        if getattr(boxes, "id", None) is not None
                        else list(range(len(boxes)))
                    )

                    alert_tids = [
                        track_ids[i]
                        for i in range(len(boxes))
                        if str(names.get(int(boxes.cls[i].item()), "")) == self.alert_class
                    ]
                    track_statuses = tracker.update(frame_idx, alert_tids) if use_tracking else {}

                    for i in range(len(boxes)):
                        xyxy = boxes.xyxy[i].tolist()
                        score = float(boxes.conf[i].item())
                        cls_id = int(boxes.cls[i].item())
                        cls_name = str(names.get(cls_id, f"class_{cls_id}"))
                        tid = track_ids[i]
                        class_totals[cls_name] = class_totals.get(cls_name, 0) + 1

                        if cls_name == self.alert_class:
                            if use_tracking:
                                status = track_statuses.get(tid)
                                is_confirmed = bool(status and status.confirmed)
                                color = CLASS_COLORS["unattended_luggage"] if is_confirmed else PENDING_ALERT_COLOR
                                tag = "ALERT" if is_confirmed else "PENDING"
                                elapsed = status.elapsed_seconds if status else 0.0
                                label = f"[{tag}] #{tid} {cls_name} {score:.2f} ({elapsed:.1f}s)"
                                if is_confirmed:
                                    confirmed_track_ids.add(tid)
                                    total_alerts_confirmed += 1
                            else:
                                color = CLASS_COLORS["unattended_luggage"]
                                label = f"[ALERT] {cls_name} {score:.2f}"
                                total_alerts_confirmed += 1
                        else:
                            color = CLASS_COLORS.get(cls_name, (200, 200, 200))
                            id_part = f"#{tid} " if use_tracking else ""
                            label = f"{id_part}{cls_name} {score:.2f}"

                        _draw_detection(annotated, xyxy, label, color)

                writer.write(annotated)
                frame_idx += 1
                if progress_callback is not None:
                    progress_callback(frame_idx, total_to_process)
        finally:
            cap.release()
            writer.release()

        return {
            "input_video": str(in_path),
            "output_video": str(out_path),
            "frames_processed": frame_idx,
            "fps": fps,
            "tracking_enabled": use_tracking,
            "confirmed_alert_tracks": len(confirmed_track_ids),
            "confirmed_alert_frames": total_alerts_confirmed,
            "class_detections": class_totals,
        }
