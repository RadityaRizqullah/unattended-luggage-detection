"""Matplotlib visualization helpers for training logs and evaluation metrics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_curves(results_csv: str | Path, output_path: str | Path) -> Path:
    """Plot training/validation losses and detection metrics from Ultralytics results.csv."""
    csv_path = Path(results_csv)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    epochs = df["epoch"] if "epoch" in df.columns else range(1, len(df) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Training & Validation Performance", fontsize=14, fontweight="bold")

    # 1. Box / Cls / DFL Train Losses
    ax = axes[0, 0]
    for col in df.columns:
        if col.startswith("train/") and col.endswith("loss"):
            ax.plot(epochs, df[col], label=col.replace("train/", ""))
    ax.set_title("Training Losses")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()

    # 2. Validation Losses
    ax = axes[0, 1]
    for col in df.columns:
        if col.startswith("val/") and col.endswith("loss"):
            ax.plot(epochs, df[col], label=col.replace("val/", ""))
    ax.set_title("Validation Losses")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()

    # 3. mAP Metrics
    ax = axes[1, 0]
    for col in df.columns:
        if "mAP50" in col:
            ax.plot(epochs, df[col], label=col.split("/")[-1])
    ax.set_title("Validation mAP")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("mAP")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()

    # 4. Precision & Recall
    ax = axes[1, 1]
    for col in df.columns:
        if "precision" in col.lower() or "recall" in col.lower():
            ax.plot(epochs, df[col], label=col.split("/")[-1])
    ax.set_title("Precision & Recall")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_evaluation_metrics(metrics: dict[str, Any], output_path: str | Path) -> Path:
    """Plot per-class AP50, AP50-95, Precision, and Recall bar chart."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    per_class = metrics.get("per_class", {})
    classes = list(per_class.keys())

    fig, ax = plt.subplots(figsize=(10, 5))
    if not classes:
        ax.text(0.5, 0.5, "No per-class metrics available", ha="center", va="center")
    else:
        x = list(range(len(classes)))
        width = 0.2
        metric_keys = [("ap50", "AP@50"), ("ap50_95", "AP@50-95"), ("precision", "Precision"), ("recall", "Recall")]
        for idx, (key, label) in enumerate(metric_keys):
            vals = [float(per_class[c].get(key, 0.0)) for c in classes]
            offsets = [xi + (idx - 1.5) * width for xi in x]
            ax.bar(offsets, vals, width=width, label=label)

        ax.set_xticks(x)
        ax.set_xticklabels(classes, fontsize=10)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Score")
        ax.set_title(f"Per-Class Evaluation Metrics ({metrics.get('split', 'val')} split)", fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        ax.legend()

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
