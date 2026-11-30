"""Metrics, reproducibility seeding, visualization, and EDA helper utilities.

Primary leaderboard metric: weighted F1-score
(`sklearn.metrics.f1_score(y_true, y_pred, average="weighted", zero_division=0)`).
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

PALETTE: list[str] = [
    "#2a78d6",
    "#eb6834",
    "#1baf7a",
    "#eda100",
    "#e87ba4",
    "#008300",
    "#4a3aa7",
    "#e34948",
]


def set_seed(seed: int = 42) -> np.random.Generator:
    """Seed Python, NumPy (and PyTorch if installed) and return a seeded NumPy Generator."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return np.random.default_rng(seed)


def apply_plot_style(
    palette: Sequence[str] | None = None,
    font_scale: float = 1.1,
) -> None:
    """Configure the shared colour-blind-safe plot style (seaborn or matplotlib fallback)."""
    colors = list(palette) if palette is not None else PALETTE
    try:
        import seaborn as sns

        sns.set_theme(
            style="whitegrid",
            palette=colors,
            font_scale=font_scale,
            rc={"grid.color": "#e1e0d9", "axes.edgecolor": "#c3c2b7", "lines.linewidth": 2},
        )
    except ImportError:
        plt.rcParams.update(
            {
                "axes.prop_cycle": plt.cycler(color=colors),
                "axes.grid": True,
                "grid.color": "#e1e0d9",
                "axes.edgecolor": "#c3c2b7",
                "lines.linewidth": 2,
                "font.size": 11,
                "axes.titlesize": 12,
            }
        )


def print_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Print and return Accuracy, Macro Precision/Recall/F1, and Weighted F1."""
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    print(f"Accuracy:            {metrics['accuracy']:.4f}")
    print(f"Precision (macro):   {metrics['precision_macro']:.4f}")
    print(f"Recall (macro):      {metrics['recall_macro']:.4f}")
    print(f"F1 score (macro):    {metrics['f1_macro']:.4f}")
    print(f"F1 score (weighted): {metrics['f1_weighted']:.4f}  <-- Leaderboard metric")
    return metrics


def image_path(data_dir: Path, split: str, image_id: str) -> Path:
    """Return the local PNG path for `image_id` inside `data_dir / split`."""
    return Path(data_dir) / split / f"{image_id}.png"


def load_rgb(data_dir: Path, split: str, image_id: str) -> np.ndarray:
    """Load a single image as an `(H, W, 3)` uint8 RGB NumPy array."""
    with Image.open(image_path(data_dir, split, image_id)) as im:
        return np.asarray(im.convert("RGB"))


def show_image_grid(
    data_dir: Path,
    ids: Sequence[str],
    split: str = "train",
    titles: Sequence[str] | None = None,
    cols: int = 5,
    figsize_per_tile: float = 2.6,
    suptitle: str | None = None,
) -> None:
    """Display a grid of RGB images given a sequence of sample IDs."""
    n = len(ids)
    if n == 0:
        return
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(figsize_per_tile * cols, figsize_per_tile * rows),
        squeeze=False,
    )
    for ax in axes.flat[n:]:
        ax.axis("off")
    for i, (ax, img_id) in enumerate(zip(axes.flat, ids)):
        ax.imshow(load_rgb(data_dir, split, img_id))
        ax.set_title(titles[i] if titles is not None else img_id, fontsize=9)
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=1.01)
    plt.tight_layout()
    plt.show()


def show_samples_per_class(
    data_dir: Path,
    train_df: pd.DataFrame,
    num_classes: int = 10,
    samples_per_class: int = 3,
    rng: np.random.Generator | None = None,
    split: str = "train",
    suptitle: str = "Random Training Samples per Class",
) -> None:
    """Display a `(samples_per_class x num_classes)` grid of random images per class."""
    generator = rng if rng is not None else np.random.default_rng(42)
    fig, axes = plt.subplots(
        samples_per_class,
        num_classes,
        figsize=(2.0 * num_classes, 2.2 * samples_per_class),
        squeeze=False,
    )
    for k in range(num_classes):
        class_ids = train_df.loc[train_df["label"] == k, "id"].to_numpy()
        chosen = generator.choice(class_ids, size=min(samples_per_class, len(class_ids)), replace=False)
        for row, img_id in enumerate(chosen):
            ax = axes[row, k]
            ax.imshow(load_rgb(data_dir, split, img_id))
            ax.axis("off")
            if row == 0:
                ax.set_title(f"Class {k}\n(n={len(class_ids)})", fontsize=10)
        for row in range(len(chosen), samples_per_class):
            axes[row, k].axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=14, y=1.02)
    plt.tight_layout()
    plt.show()
