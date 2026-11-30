"""Metrics, reproducibility seeding, visualization, and EDA helper utilities.

Primary leaderboard metric: weighted F1-score
(`sklearn.metrics.f1_score(y_true, y_pred, average="weighted", zero_division=0)`).
"""

from __future__ import annotations

import hashlib
import io
import os
import random
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dctn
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
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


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


def _inspect_one(item: tuple[Path, str, str, int | None]) -> dict:
    """Decode one image from memory (single disk read) and compute file + RGB statistics."""
    data_dir, split, img_id, label = item
    path = image_path(data_dir, split, img_id)
    raw_bytes = path.read_bytes()
    rec: dict = {
        "id": img_id,
        "file_bytes": len(raw_bytes),
        "md5": hashlib.md5(raw_bytes).hexdigest(),
        "readable": True,
    }
    if label is not None:
        rec["label"] = int(label)

    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            rec["width"], rec["height"] = im.size
            rec["mode"] = im.mode
            arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0

        ch_mean = arr.mean(axis=(0, 1))
        ch_std = arr.std(axis=(0, 1))
        rec.update(
            {
                "mean_r": float(ch_mean[0]),
                "mean_g": float(ch_mean[1]),
                "mean_b": float(ch_mean[2]),
                "std_r": float(ch_std[0]),
                "std_g": float(ch_std[1]),
                "std_b": float(ch_std[2]),
                "brightness": float(arr.mean()),
                "contrast": float(arr.std()),
                "min_val": float(arr.min()),
                "max_val": float(arr.max()),
                "zero_frac": float((arr == 0.0).mean()),
                "sat_frac": float((arr == 1.0).mean()),
                "color_spread": float(ch_mean.max() - ch_mean.min()),
                "r_minus_b": float(ch_mean[0] - ch_mean[2]),
            }
        )
    except Exception as exc:
        rec["readable"] = False
        rec["error"] = str(exc)

    return rec


def compute_image_stats(
    data_dir: Path,
    df: pd.DataFrame,
    split: str,
    max_samples: int | None = None,
    seed: int = 42,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Extract file metadata, MD5 hash, and per-image RGB statistics in parallel."""
    work_df = (
        df
        if (max_samples is None or max_samples >= len(df))
        else df.sample(max_samples, random_state=seed)
    )
    has_label = "label" in work_df.columns
    items = [
        (data_dir, split, row.id, row.label if has_label else None)
        for row in work_df.itertuples(index=False)
    ]
    workers = max_workers if max_workers is not None else min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_inspect_one, items))
    return pd.DataFrame(records)


def compute_dataset_rgb_stats(stats_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact dataset-wide RGB mean and std from per-image `stats_df`."""
    mean_rgb = stats_df[["mean_r", "mean_g", "mean_b"]].mean().to_numpy()
    std_rgb = np.sqrt(
        stats_df[["std_r", "std_g", "std_b"]].pow(2).mean().to_numpy()
        + stats_df[["mean_r", "mean_g", "mean_b"]].var(ddof=0).to_numpy()
    )
    return mean_rgb, std_rgb


def compute_spatial_moments(
    data_dir: Path,
    train_df: pd.DataFrame,
    num_classes: int = 10,
    image_size: int = 256,
    split: str = "train",
    max_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Stream training images to compute global mean/std and per-class mean images."""
    global_sum = np.zeros((image_size, image_size, 3), dtype=np.float64)
    global_sq = np.zeros((image_size, image_size, 3), dtype=np.float64)
    class_sum = np.zeros((num_classes, image_size, image_size, 3), dtype=np.float64)
    class_cnt = np.zeros(num_classes, dtype=np.int64)

    workers = max_workers if max_workers is not None else min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for label, img in pool.map(
            lambda r: (int(r.label), load_rgb(data_dir, split, r.id).astype(np.float64) / 255.0),
            train_df.itertuples(index=False),
        ):
            global_sum += img
            global_sq += img * img
            class_sum[label] += img
            class_cnt[label] += 1

    global_mean = global_sum / len(train_df)
    global_std = np.sqrt(np.maximum(global_sq / len(train_df) - global_mean**2, 0.0))
    class_means = class_sum / np.maximum(class_cnt[:, None, None, None], 1)
    return global_mean, global_std, class_means, class_cnt


def _phash_one(item: tuple[Path, str, str, int, int]) -> np.ndarray:
    """Compute a 2D-DCT perceptual hash bit vector for one image."""
    data_dir, split, img_id, hash_size, highfreq_factor = item
    img_size = hash_size * highfreq_factor
    with Image.open(image_path(data_dir, split, img_id)) as im:
        gray = im.convert("L").resize((img_size, img_size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.float32)
    dct_low = dctn(pixels, type=2)[:hash_size, :hash_size]
    median = float(np.median(dct_low))
    return (dct_low > median).astype(np.uint8).ravel()


def compute_phash_bits(
    data_dir: Path,
    df: pd.DataFrame,
    split: str,
    hash_size: int = 8,
    highfreq_factor: int = 4,
    max_workers: int | None = None,
) -> np.ndarray:
    """Compute `(N, hash_size**2)` uint8 DCT perceptual hash bit vectors in parallel."""
    items = [
        (data_dir, split, row.id, hash_size, highfreq_factor)
        for row in df.itertuples(index=False)
    ]
    workers = max_workers if max_workers is not None else min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        bits = list(pool.map(_phash_one, items))
    return np.vstack(bits) if bits else np.empty((0, hash_size * hash_size), dtype=np.uint8)


def find_phash_near_duplicates(
    bits_a: np.ndarray,
    ids_a: Sequence[str],
    max_hamming: int = 8,
    labels_a: Sequence[int] | None = None,
    bits_b: np.ndarray | None = None,
    ids_b: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Find image pairs whose pHash Hamming distance is `<= max_hamming`.

    If `bits_b` is `None`, searches unique pairs within `bits_a` (`i < j`).
    Otherwise searches cross-split pairs between `bits_a` and `bits_b`.
    """
    n_bits = bits_a.shape[1]
    signed_a = 2.0 * bits_a.astype(np.float32) - 1.0
    if bits_b is None:
        dists = np.rint((n_bits - signed_a @ signed_a.T) * 0.5).astype(np.int16)
        rows, cols = np.where(np.triu(dists <= max_hamming, k=1))
        data: dict = {
            "id_1": [ids_a[i] for i in rows],
            "id_2": [ids_a[j] for j in cols],
            "hamming": dists[rows, cols].astype(int),
        }
        if labels_a is not None:
            l1 = [int(labels_a[i]) for i in rows]
            l2 = [int(labels_a[j]) for j in cols]
            data["label_1"] = l1
            data["label_2"] = l2
            data["same_label"] = [a == b for a, b in zip(l1, l2)]
        return pd.DataFrame(data).sort_values("hamming", kind="mergesort").reset_index(drop=True)

    if ids_b is None:
        raise ValueError("`ids_b` must be provided when `bits_b` is not None.")
    signed_b = 2.0 * bits_b.astype(np.float32) - 1.0
    dists = np.rint((n_bits - signed_a @ signed_b.T) * 0.5).astype(np.int16)
    rows, cols = np.where(dists <= max_hamming)
    data = {
        "train_id": [ids_a[i] for i in rows],
        "test_id": [ids_b[j] for j in cols],
        "hamming": dists[rows, cols].astype(int),
    }
    if labels_a is not None:
        data["train_label"] = [int(labels_a[i]) for i in rows]
    return pd.DataFrame(data).sort_values("hamming", kind="mergesort").reset_index(drop=True)
