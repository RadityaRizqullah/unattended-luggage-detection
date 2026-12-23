"""Streamlit frontend for Unattended Luggage Detection System."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from luggage_detector.config import load_config
from luggage_detector.inference import LuggagePredictor

st.set_page_config(
    page_title="Unattended Luggage Detection",
    page_icon="🧳",
    layout="wide",
)


def _discover_configs() -> list[Path]:
    configs = [Path("configs/default.yaml")]
    exp_dir = Path("configs/experiments")
    if exp_dir.exists():
        configs.extend(sorted(exp_dir.glob("*.yaml")))
    return [c for c in configs if c.exists()]


def _discover_weights() -> list[Path]:
    runs_dir = Path("runs")
    if not runs_dir.exists():
        return []
    return sorted(runs_dir.rglob("best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)


@st.cache_resource
def _get_predictor(config_path: str, weights_path: str | None) -> LuggagePredictor:
    cfg = load_config(config_path=config_path)
    return LuggagePredictor(cfg, weights_path=weights_path)


def main() -> None:
    config_files = _discover_configs()
    if not config_files:
        st.error("No configuration files found under `configs/`.")
        return

    with st.sidebar:
        st.header("Configuration")
        selected_config = st.selectbox(
            "Experiment Config",
            options=[str(p) for p in config_files],
            index=0,
        )
        cfg = load_config(config_path=selected_config)

        discovered_weights = _discover_weights()
        weight_options = ["Auto-resolve (latest best.pt or base model)"] + [
            str(p) for p in discovered_weights
        ]
        selected_weight_opt = st.selectbox("Model Weights", options=weight_options)
        custom_weight = st.text_input("Or custom weights path (.pt)", value="")

        weights_arg: str | None = None
        if custom_weight.strip():
            weights_arg = custom_weight.strip()
        elif selected_weight_opt != weight_options[0]:
            weights_arg = selected_weight_opt

        st.subheader("Detection Settings")
        conf_threshold = st.slider(
            "Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(cfg.inference.conf_threshold),
            step=0.05,
        )
        iou_threshold = st.slider(
            "IoU Threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(cfg.inference.iou_threshold),
            step=0.05,
        )
        imgsz = st.select_slider(
            "Inference Image Size",
            options=[320, 480, 640, 768, 960],
            value=int(cfg.inference.imgsz) if int(cfg.inference.imgsz) in [320, 480, 640, 768, 960] else 640,
        )

        st.subheader("Video Tracking & Persistence")
        tracking_enabled = st.checkbox(
            "Enable ByteTrack Persistence Filter",
            value=bool(cfg.tracking.enabled),
        )
        min_frames = st.number_input(
            "Min Persistence Frames",
            min_value=1,
            max_value=300,
            value=int(cfg.tracking.min_persistence_frames),
        )
        min_seconds = st.number_input(
            "Min Persistence Seconds",
            min_value=0.0,
            max_value=60.0,
            value=float(cfg.tracking.min_persistence_seconds),
            step=0.5,
        )

    st.title(str(cfg.ui.title))
    st.caption(
        f"Active config: `{selected_config}` | Architecture: `{cfg.model.architecture}` | "
        f"Alert class: `{cfg.inference.alert_class}`"
    )

    tab_img, tab_vid, tab_exp = st.tabs(["Image Detection", "Video Detection", "Experiments & Metrics"])

    with tab_img:
        uploaded_img = st.file_uploader(
            "Upload an airport CCTV image",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="image_uploader",
        )
        if uploaded_img is not None:
            pil_img = Image.open(uploaded_img).convert("RGB")
            img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            with st.spinner("Running object detection..."):
                predictor = _get_predictor(selected_config, weights_arg)
                annotated_bgr, detections = predictor.predict_image(
                    img_bgr,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    imgsz=imgsz,
                )

            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
            alerts = [d for d in detections if d["is_alert"]]
            if alerts:
                st.error(f"ALERT: Detected {len(alerts)} unattended luggage item(s)!")
            else:
                st.success("No unattended luggage detected at current threshold.")

            col1, col2 = st.columns(2)
            with col1:
                st.image(pil_img, caption="Original Image", use_container_width=True)
            with col2:
                st.image(annotated_rgb, caption=f"Detections ({len(detections)})", use_container_width=True)

            if detections:
                st.subheader("Detection Details")
                st.dataframe(pd.DataFrame(detections), use_container_width=True)

    with tab_vid:
        uploaded_vid = st.file_uploader(
            "Upload a CCTV video",
            type=["mp4", "avi", "mov", "mkv"],
            key="video_uploader",
        )
        if uploaded_vid is not None and st.button("Run Video Detection", type="primary"):
            with tempfile.TemporaryDirectory() as tmpdir:
                in_path = Path(tmpdir) / uploaded_vid.name
                out_path = Path(tmpdir) / f"annotated_{Path(uploaded_vid.name).stem}.mp4"
                in_path.write_bytes(uploaded_vid.read())

                progress_bar = st.progress(0, text="Processing video frames...")

                def _on_progress(done: int, total: int) -> None:
                    if total > 0:
                        pct = min(100, int(done * 100 / total))
                        progress_bar.progress(pct, text=f"Processed frame {done}/{total}")

                predictor = _get_predictor(selected_config, weights_arg)
                summary = predictor.predict_video(
                    input_path=in_path,
                    output_path=out_path,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    imgsz=imgsz,
                    tracking_enabled=tracking_enabled,
                    min_persistence_frames=int(min_frames),
                    min_persistence_seconds=float(min_seconds),
                    progress_callback=_on_progress,
                )
                progress_bar.empty()

                m1, m2, m3 = st.columns(3)
                m1.metric("Frames Processed", summary["frames_processed"])
                m2.metric("Confirmed Alert Tracks", summary["confirmed_alert_tracks"])
                m3.metric("Confirmed Alert Frames", summary["confirmed_alert_frames"])

                st.json(summary)
                video_bytes = out_path.read_bytes()
                st.download_button(
                    label="Download Annotated Video (.mp4)",
                    data=video_bytes,
                    file_name=out_path.name,
                    mime="video/mp4",
                )

    with tab_exp:
        runs_dir = Path(cfg.experiment.output_dir)
        if not runs_dir.exists():
            st.info("No training runs found yet. Run `python scripts/train.py` to create an experiment.")
        else:
            run_dirs = sorted(
                [p for p in runs_dir.iterdir() if p.is_dir()],
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            if not run_dirs:
                st.info("No experiment directories found under `runs/`.")
            else:
                selected_run = st.selectbox("Select Experiment Run", options=[str(p) for p in run_dirs])
                run_path = Path(selected_run)

                curves_img = run_path / "training_curves.png"
                if curves_img.exists():
                    st.subheader("Training & Validation Curves")
                    st.image(str(curves_img), use_container_width=True)

                eval_dir = run_path / "eval"
                if eval_dir.exists():
                    for metrics_file in sorted(eval_dir.glob("eval_metrics_*.json")):
                        st.subheader(f"Evaluation Metrics ({metrics_file.stem})")
                        metrics_data = json.loads(metrics_file.read_text(encoding="utf-8"))
                        overall = metrics_data.get("overall", {})
                        c1, c2, c3, c4, c5 = st.columns(5)
                        c1.metric("mAP@50", f"{overall.get('map50', 0.0):.3f}")
                        c2.metric("mAP@50-95", f"{overall.get('map50_95', 0.0):.3f}")
                        c3.metric("Precision", f"{overall.get('precision', 0.0):.3f}")
                        c4.metric("Recall", f"{overall.get('recall', 0.0):.3f}")
                        c5.metric("F1", f"{overall.get('f1', 0.0):.3f}")

                        per_class_plot = Path(metrics_data.get("per_class_plot", ""))
                        if per_class_plot.exists():
                            st.image(str(per_class_plot), use_container_width=True)

                for extra_plot_name in ["confusion_matrix.png", "PR_curve.png", "F1_curve.png"]:
                    matches = list(run_path.rglob(extra_plot_name))
                    if matches:
                        st.subheader(extra_plot_name.replace("_", " ").replace(".png", ""))
                        st.image(str(matches[0]), use_container_width=True)

                snapshot = run_path / "config_snapshot.yaml"
                if snapshot.exists():
                    with st.expander("Resolved Config Snapshot"):
                        st.code(snapshot.read_text(encoding="utf-8"), language="yaml")


if __name__ == "__main__":
    main()
