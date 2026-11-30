"""Metrics, reproducibility seeding, visualization, and EDA helper utilities.

Primary leaderboard metric: weighted F1-score
(`sklearn.metrics.f1_score(y_true, y_pred, average="weighted", zero_division=0)`).
"""

from __future__ import annotations

import random
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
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
