"""Metrics, reproducibility seeding, visualization, and EDA helper utilities.

Primary leaderboard metric: weighted F1-score
(`sklearn.metrics.f1_score(y_true, y_pred, average="weighted", zero_division=0)`).
"""

from __future__ import annotations

import copy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import math
import os
import platform
import random
import re
import subprocess
import time
import tomllib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.fft import dctn
from scipy.ndimage import gaussian_filter
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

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
VALID_METRICS: tuple[str, ...] = ("weighted_f1", "macro_f1", "accuracy")
VALID_BLEND_MODES: tuple[str, ...] = ("arithmetic", "geometric")
METRIC_LABELS: dict[str, str] = {
    "loss": "Loss",
    "weighted_f1": "F1 score (weighted)",
    "macro_f1": "F1 score (macro)",
    "accuracy": "Accuracy",
}


def set_seed(seed: int = 42) -> np.random.Generator:
    """Seed Python, NumPy, and PyTorch RNGs for reproducible runs.

    Args:
        seed: Integer random seed applied across ``random``, ``numpy``, and
            ``torch`` (CPU and all CUDA devices when available).

    Returns:
        Seeded ``np.random.Generator`` initialized with ``seed``.
    """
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
    """Configure the shared colour-blind-safe plotting theme.

    Uses ``seaborn.set_theme`` when seaborn is installed, falling back cleanly
    to equivalent ``matplotlib.rcParams`` settings otherwise.

    Args:
        palette: Optional sequence of hex colour strings; defaults to ``PALETTE``.
        font_scale: Multiplicative scaling factor forwarded to seaborn when present.

    Returns:
        None.
    """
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
    """Compute, print, and return summary classification metrics.

    Highlights the competition leaderboard metric (Weighted F1) alongside
    Accuracy and Macro Precision/Recall/F1 for class-level visibility.

    Args:
        y_true: 1D array of ground-truth integer class labels.
        y_pred: 1D array of predicted integer class labels.

    Returns:
        Dictionary with keys ``accuracy``, ``precision_macro``, ``recall_macro``,
        ``f1_macro``, and ``f1_weighted``.
    """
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
    """Build the filesystem path to a single competition PNG image.

    Args:
        data_dir: Root directory containing split subdirectories.
        split: Dataset split subfolder name (e.g., ``'train'`` or ``'test'``).
        image_id: Stem identifier of the image without the ``.png`` extension.

    Returns:
        Resolved ``Path`` pointing to ``data_dir / split / f'{image_id}.png'``.
    """
    return Path(data_dir) / split / f"{image_id}.png"


def load_rgb(data_dir: Path, split: str, image_id: str) -> np.ndarray:
    """Load a single PNG image from disk as an RGB uint8 NumPy array.

    Args:
        data_dir: Root directory containing split subdirectories.
        split: Dataset split subfolder name (e.g., ``'train'`` or ``'test'``).
        image_id: Stem identifier of the image to decode.

    Returns:
        NumPy uint8 array of shape ``(H, W, 3)`` in RGB channel order.
    """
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
    """Render a grid of RGB images for visual inspection.

    Args:
        data_dir: Root directory containing split subdirectories.
        ids: Ordered sequence of image IDs to display.
        split: Dataset split subfolder containing the images.
        titles: Optional per-tile titles aligned with ``ids``; defaults to ``ids``.
        cols: Maximum number of image columns per row.
        figsize_per_tile: Figure size in inches allocated per tile side.
        suptitle: Optional figure-level title.

    Returns:
        None.
    """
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
    """Render a ``(samples_per_class x num_classes)`` grid of random samples per class.

    Args:
        data_dir: Root directory containing the image split folder.
        train_df: Labeled DataFrame containing ``'id'`` and ``'label'`` columns.
        num_classes: Total number of classes to display as columns.
        samples_per_class: Number of random rows sampled without replacement per class.
        rng: Optional NumPy random generator; defaults to ``default_rng(42)``.
        split: Split subfolder name containing the images.
        suptitle: Figure title displayed above the grid.

    Returns:
        None.
    """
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
    """Decode one image from a single disk read and compute integrity and RGB stats.

    Args:
        item: Tuple ``(data_dir, split, img_id, label)`` describing the target image.

    Returns:
        Dictionary containing file byte size, MD5 hash, readability flag, image
        dimensions/mode, and per-channel photometric statistics in ``[0, 1]``.
    """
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
    """Extract file metadata, MD5 hashes, and per-image RGB statistics in parallel.

    Args:
        data_dir: Root directory containing the split image folder.
        df: DataFrame with an ``'id'`` column (and optional ``'label'`` column).
        split: Subdirectory name under ``data_dir`` (``'train'`` or ``'test'``).
        max_samples: Optional sample cap for faster exploratory profiling.
        seed: Random seed used when subsampling ``df``.
        max_workers: Thread pool worker count; defaults to ``min(8, cpu_count)``.

    Returns:
        DataFrame with one row per scanned image containing integrity, MD5, and
        photometric summary columns.
    """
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
    """Pool exact dataset-wide RGB mean and std from per-image summary statistics.

    Applies the law of total variance across per-image channel means and standard
    deviations (exact because all images share identical pixel counts).

    Args:
        stats_df: DataFrame with ``mean_r/g/b`` and ``std_r/g/b`` columns.

    Returns:
        Tuple ``(mean_rgb, std_rgb)`` of shape-``(3,)`` float NumPy arrays.
    """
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
    """Stream training images to compute per-pixel global and per-class spatial moments.

    Args:
        data_dir: Root directory containing the image split folder.
        train_df: Labeled DataFrame with ``'id'`` and ``'label'`` columns.
        num_classes: Total number of classes.
        image_size: Square spatial resolution of all input images.
        split: Split subfolder name containing the images.
        max_workers: Thread pool size for parallel PNG decoding.

    Returns:
        Tuple ``(global_mean, global_std, class_means, class_cnt)`` where
        ``global_mean`` and ``global_std`` have shape ``(H, W, 3)``,
        ``class_means`` has shape ``(num_classes, H, W, 3)``, and ``class_cnt``
        has shape ``(num_classes,)``.
    """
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
    """Compute a 2D-DCT perceptual hash bit vector for a single image.

    Args:
        item: Tuple ``(data_dir, split, img_id, hash_size, highfreq_factor)``.

    Returns:
        1D uint8 binary vector of length ``hash_size ** 2``.
    """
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
    """Compute 2D-DCT perceptual hash bit vectors for all images in parallel.

    Args:
        data_dir: Root directory containing the image split folder.
        df: DataFrame containing an ``'id'`` column.
        split: Dataset split subfolder name.
        hash_size: Side length of the retained low-frequency DCT block (8 -> 64 bits).
        highfreq_factor: Resampling multiplier applied before the 2D DCT.
        max_workers: Thread pool worker count; defaults to ``min(8, cpu_count)``.

    Returns:
        Uint8 NumPy matrix of shape ``(len(df), hash_size ** 2)``.
    """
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


def extract_efficientnet_embeddings(
    data_dir: Path,
    ids: Sequence[str],
    split: str = "train",
    image_size: int = 224,
    batch_size: int = 64,
    device: str | None = None,
    cache_path: Path | None = None,
    force_recompute: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Extract L2-normalized 1,280-d EfficientNet-B0 GAP embeddings with optional caching.

    Uses general-purpose ImageNet-1K EfficientNet-B0 weights with the classifier
    replaced by an identity layer so dot products equal cosine similarities.

    Args:
        data_dir: Root directory containing the split image folder.
        ids: Ordered sequence of image IDs to embed.
        split: Split subfolder name containing the images.
        image_size: Square input resolution fed to EfficientNet-B0.
        batch_size: Inference batch size.
        device: Optional PyTorch device string; defaults to CUDA if available.
        cache_path: Optional ``.npz`` cache path reused when IDs match exactly.
        force_recompute: If True, recompute embeddings even when ``cache_path`` exists.

    Returns:
        Tuple ``(embeddings, extracted_ids)`` with ``embeddings`` of shape
        ``(len(ids), 1280)`` (float32, unit L2 norm) aligned to ``extracted_ids``.
    """
    id_list = [str(i) for i in ids]

    # Reuse cached embeddings when present and aligned with the requested ID order
    if cache_path is not None and cache_path.is_file() and not force_recompute:
        with np.load(cache_path, allow_pickle=False) as cached:
            cached_ids = cached["ids"].astype(str).tolist()
            if cached_ids == id_list:
                return cached["embeddings"].astype(np.float32), cached_ids

    import torch
    import torch.nn.functional as F
    import torchvision
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    torch_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    class _ImageIdDataset(Dataset):
        """Lazy image dataset yielding normalized RGB tensors paired with string IDs."""

        def __init__(self, sample_ids: list[str]) -> None:
            """Store the ordered image IDs to decode lazily.

            Args:
                sample_ids: Sequence of string image IDs.
            """
            self.sample_ids = sample_ids

        def __len__(self) -> int:
            """Return the number of images queued for embedding extraction.

            Returns:
                Integer length of ``self.sample_ids``.
            """
            return len(self.sample_ids)

        def __getitem__(self, idx: int):
            """Decode and preprocess one RGB image together with its ID.

            Args:
                idx: Zero-based sample index.

            Returns:
                Tuple ``(tensor, img_id)`` of normalized image tensor and ID string.
            """
            img_id = self.sample_ids[idx]
            with Image.open(image_path(data_dir, split, img_id)) as im:
                tensor = transform(im.convert("RGB"))
            return tensor, img_id

    loader = DataLoader(
        _ImageIdDataset(id_list),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(torch_device.type == "cuda"),
    )

    # General-purpose pretrained EfficientNet-B0 with classifier head removed (1,280-d GAP vector)
    weights = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
    model = torchvision.models.efficientnet_b0(weights=weights)
    model.classifier = torch.nn.Identity()
    model.requires_grad_(False)
    model = model.to(torch_device).eval()

    embeddings: list[np.ndarray] = []
    extracted_ids: list[str] = []
    with torch.inference_mode():
        for images, batch_ids in loader:
            features = model(images.to(torch_device))
            # L2-normalize so dot product directly equals cosine similarity
            features = F.normalize(features, p=2, dim=1)
            embeddings.append(features.cpu().numpy())
            extracted_ids.extend(batch_ids)

    matrix = np.concatenate(embeddings, axis=0).astype(np.float32)
    assert matrix.shape == (len(id_list), 1280), f"Unexpected embedding shape: {matrix.shape}"
    assert extracted_ids == id_list, "Extracted ID order does not match input IDs."
    assert np.isfinite(matrix).all(), "Non-finite values detected in embeddings."
    assert np.allclose(np.linalg.norm(matrix, axis=1), 1.0, atol=1e-5), "Embeddings are not unit-normalized."

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache_path, ids=np.asarray(extracted_ids, dtype=str), embeddings=matrix)

    return matrix, extracted_ids


def compute_cosine_similarity_candidates(
    embeddings: np.ndarray,
    image_ids: Sequence[str],
    top_k: int = 5,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Compute pairwise cosine similarities and return unique top-k neighbor pairs.

    Args:
        embeddings: Unit-normalized 2D float matrix of shape ``(N, D)``.
        image_ids: Sequence of ``N`` string image IDs aligned with ``embeddings``.
        top_k: Number of nearest neighbors retained per image before deduplicating pairs.

    Returns:
        Tuple ``(similarity_matrix, cosine_pairs)`` where ``similarity_matrix`` has
        shape ``(N, N)`` (diagonal set to ``-inf``) and ``cosine_pairs`` has columns
        ``['id_a', 'id_b', 'cosine']`` sorted descending by cosine similarity.
    """
    ids = np.asarray(image_ids, dtype=str)
    # Embeddings are unit-normalized, so the Gram matrix gives pairwise cosine similarities
    similarity_matrix = np.clip(embeddings @ embeddings.T, -1.0, 1.0)
    np.fill_diagonal(similarity_matrix, -np.inf)

    pairs: list[tuple[str, str, float]] = []
    for i in range(len(ids)):
        nearest = np.argsort(-similarity_matrix[i], kind="stable")[:top_k]
        for j in nearest:
            id_a, id_b = (ids[i], ids[j]) if ids[i] < ids[j] else (ids[j], ids[i])
            pairs.append((str(id_a), str(id_b), float(similarity_matrix[i, j])))

    cosine_pairs = (
        pd.DataFrame(pairs, columns=["id_a", "id_b", "cosine"])
        .sort_values("cosine", ascending=False, kind="mergesort")
        .drop_duplicates(subset=["id_a", "id_b"])
        .reset_index(drop=True)
    )
    assert (cosine_pairs["id_a"] != cosine_pairs["id_b"]).all()
    assert not cosine_pairs.duplicated(["id_a", "id_b"]).any()
    return similarity_matrix, cosine_pairs


def show_nearest_neighbors(
    data_dir: Path,
    query_idx: int,
    image_ids: Sequence[str],
    labels_lookup: dict[str, int] | pd.Series,
    similarity_matrix: np.ndarray,
    top_k: int = 5,
    split: str = "train",
    suptitle: str = "Cosine Similarity — Image Retrieval",
) -> None:
    """Plot a query image alongside its top-k nearest neighbors by cosine similarity.

    Args:
        data_dir: Root directory containing the split image folder.
        query_idx: Zero-based row index of the query image in ``similarity_matrix``.
        image_ids: Sequence of string image IDs aligned to ``similarity_matrix``.
        labels_lookup: Mapping from image ID to integer class label.
        similarity_matrix: Square pairwise cosine similarity matrix.
        top_k: Number of nearest neighbor images to display beside the query.
        split: Split subfolder name containing the images.
        suptitle: Optional figure title.

    Returns:
        None.
    """
    neighbors = np.argsort(-similarity_matrix[query_idx], kind="stable")[:top_k]
    fig, axes = plt.subplots(1, top_k + 1, figsize=(3.0 * (top_k + 1), 3.8))
    for ax, idx in zip(axes, [query_idx, *neighbors.tolist()]):
        img_id = str(image_ids[idx])
        label = int(labels_lookup[img_id])
        ax.imshow(load_rgb(data_dir, split, img_id))
        if idx == query_idx:
            ax.set_title(f"Query Image\n{img_id}\nLabel: {label}", color="#d64541", fontsize=10)
        else:
            ax.set_title(
                f"{img_id}\nLabel: {label}\nCosine: {similarity_matrix[query_idx, idx]:.4f}",
                fontsize=10,
            )
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=1.02)
    plt.tight_layout()
    plt.show()


def _prepare_gray_small(item: tuple[Path, str, str, int]) -> np.ndarray:
    """Convert one image to mildly smoothed, downsampled grayscale for correlation.

    Args:
        item: Tuple ``(data_dir, split, img_id, corr_size)``.

    Returns:
        Float32 2D grayscale array of shape ``(corr_size, corr_size)``.
    """
    data_dir, split, img_id, corr_size = item
    with Image.open(image_path(data_dir, split, img_id)) as im:
        gray = np.asarray(im.convert("L"), dtype=np.float32)
    smoothed = gaussian_filter(gray, sigma=0.8)
    resized = Image.fromarray(smoothed).resize((corr_size, corr_size), Image.Resampling.BOX)
    return np.asarray(resized, dtype=np.float32)


def verify_duplicate_candidates(
    data_dir: Path,
    phash_pairs: pd.DataFrame,
    cosine_pairs: pd.DataFrame,
    image_ids: Sequence[str],
    similarity_matrix: np.ndarray,
    phash_bits: np.ndarray,
    split: str = "train",
    corr_size: int = 64,
    batch_size: int = 512,
    device: str | None = None,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Merge pHash and cosine candidates and score each via D4-invariant pixel correlation.

    Evaluates all 8 dihedral (D4) rotations and flips on zero-mean unit-norm
    downsampled grayscale images and records the maximum Pearson correlation.

    Args:
        data_dir: Root directory containing the split image folder.
        phash_pairs: Candidate pairs DataFrame produced by pHash screening.
        cosine_pairs: Candidate pairs DataFrame produced by cosine retrieval.
        image_ids: Ordered sequence of all image IDs indexed by ``similarity_matrix``.
        similarity_matrix: Pairwise embedding cosine similarity matrix.
        phash_bits: Binary pHash matrix aligned to ``image_ids``.
        split: Split subfolder name containing the images.
        corr_size: Downsampled square resolution used for pixel correlation.
        batch_size: Number of candidate pairs scored per tensor batch.
        device: Optional PyTorch device string; defaults to CUDA if available.
        max_workers: Thread pool worker count for image preprocessing.

    Returns:
        Candidate DataFrame sorted descending by ``pix_corr`` with provenance flags,
        ``cosine``, ``phash_dist``, ``pix_corr``, and ``best_d4``.
    """
    import torch
    import torch.nn.functional as F

    # Normalize pair column names (`id_1`/`id_2` or `id_a`/`id_b`) and canonicalize ID ordering
    def _canonical_pairs(df: pd.DataFrame) -> pd.DataFrame:
        """Canonicalize pair columns into deduplicated lexicographically ordered ``(id_a, id_b)`` rows.

        Args:
            df: Pair DataFrame with columns ``['id_a', 'id_b']`` or ``['id_1', 'id_2']``.

        Returns:
            Deduplicated DataFrame with columns ``['id_a', 'id_b']``.
        """
        cols = ["id_a", "id_b"] if {"id_a", "id_b"}.issubset(df.columns) else ["id_1", "id_2"]
        if len(df) == 0:
            return pd.DataFrame(columns=["id_a", "id_b"])
        arr = np.sort(df[cols].astype(str).to_numpy(), axis=1)
        return pd.DataFrame(arr, columns=["id_a", "id_b"]).drop_duplicates()

    p_df = _canonical_pairs(phash_pairs)
    c_df = _canonical_pairs(cosine_pairs)

    candidate_pairs = p_df.merge(c_df, on=["id_a", "id_b"], how="outer", indicator=True)
    candidate_pairs["from_phash"] = candidate_pairs["_merge"] != "right_only"
    candidate_pairs["from_cosine"] = candidate_pairs["_merge"] != "left_only"
    candidate_pairs.drop(columns="_merge", inplace=True)

    # Map IDs to integer indices for fast matrix lookups
    id_list = [str(i) for i in image_ids]
    id_to_idx = {img_id: idx for idx, img_id in enumerate(id_list)}
    idx_a = candidate_pairs["id_a"].map(id_to_idx).to_numpy()
    idx_b = candidate_pairs["id_b"].map(id_to_idx).to_numpy()

    candidate_pairs["cosine"] = similarity_matrix[idx_a, idx_b]
    candidate_pairs["phash_dist"] = (phash_bits[idx_a] != phash_bits[idx_b]).sum(axis=1).astype(int)

    # Prepare smoothed 64x64 grayscale tensors in parallel
    workers = max_workers if max_workers is not None else min(8, os.cpu_count() or 4)
    items = [(data_dir, split, img_id, corr_size) for img_id in id_list]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        small_images = np.stack(list(pool.map(_prepare_gray_small, items)))

    torch_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # Zero-mean and L2-normalize each image so the inner product equals Pearson correlation
    pixel_tensor = torch.from_numpy(small_images).to(torch_device).flatten(start_dim=1)
    pixel_tensor = pixel_tensor - pixel_tensor.mean(dim=1, keepdim=True)
    valid_images = pixel_tensor.norm(dim=1) > 1e-6
    pixel_tensor = F.normalize(pixel_tensor, p=2, dim=1).reshape(-1, corr_size, corr_size)

    def _apply_d4(images: torch.Tensor, t: int) -> torch.Tensor:
        """Apply one of the 8 dihedral (D4) symmetry transforms indexed by ``t``.

        Args:
            images: Batch tensor of spatial images ``(..., H, W)``.
            t: Symmetry index in ``0..7`` (0..3 rotations, 4..7 flipped rotations).

        Returns:
            Transformed tensor of identical shape to ``images``.
        """
        # t = 0..3: rotations by t * 90 deg; t = 4..7: same rotations after horizontal flip
        if t >= 4:
            images = torch.flip(images, dims=(-1,))
        return torch.rot90(images, k=t % 4, dims=(-2, -1))

    # Evaluate all 8 D4 orientations per candidate pair and keep the highest correlation
    idx_a_t = torch.tensor(idx_a, dtype=torch.long, device=torch_device)
    idx_b_t = torch.tensor(idx_b, dtype=torch.long, device=torch_device)
    correlations: list[float] = []
    best_transforms: list[int] = []
    with torch.inference_mode():
        for start in range(0, len(candidate_pairs), batch_size):
            end = start + batch_size
            a = pixel_tensor[idx_a_t[start:end]]
            b = pixel_tensor[idx_b_t[start:end]]
            scores = torch.stack([(a * _apply_d4(b, t)).sum(dim=(-2, -1)) for t in range(8)], dim=1)
            best_scores, best_d4 = scores.max(dim=1)

            both_valid = valid_images[idx_a_t[start:end]] & valid_images[idx_b_t[start:end]]
            best_scores[~both_valid] = torch.nan

            correlations.extend(best_scores.cpu().tolist())
            best_transforms.extend(best_d4.cpu().tolist())

    candidate_pairs["pix_corr"] = np.clip(correlations, -1.0, 1.0)
    candidate_pairs["best_d4"] = best_transforms
    return candidate_pairs.sort_values("pix_corr", ascending=False, kind="mergesort").reset_index(drop=True)


def build_duplicate_groups(
    train_df: pd.DataFrame,
    duplicate_pairs: pd.DataFrame,
    exact_hash_df: pd.DataFrame | None = None,
    hash_col: str = "md5",
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Group verified duplicate images via Union-Find and detect label conflicts.

    Assigns each connected component its lexicographically smallest image ID as
    a stable ``group_id`` suitable for leakage-free ``StratifiedGroupKFold``.

    Args:
        train_df: Labeled training manifest with ``'id'`` and ``'label'`` columns.
        duplicate_pairs: Verified near-duplicate pairs containing ``'id_a'`` and ``'id_b'``.
        exact_hash_df: Optional table with exact file hashes to union first.
        hash_col: Column name in ``exact_hash_df`` storing the file hash.

    Returns:
        Tuple ``(group_map, group_summary, duplicate_groups, conflicting_groups)``.
    """
    parent: dict[str, str] = {str(img_id): str(img_id) for img_id in train_df["id"]}

    def _find(x: str) -> str:
        """Locate the canonical root ID of node ``x`` with path compression.

        Args:
            x: String image ID to resolve.

        Returns:
            Canonical root image ID of the component containing ``x``.
        """
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: str, b: str) -> None:
        """Merge the connected components containing ``a`` and ``b``.

        Args:
            a: First string image ID.
            b: Second string image ID.

        Returns:
            None.
        """
        root_a, root_b = _find(a), _find(b)
        if root_a != root_b:
            # Canonical group ID is the lexicographically smallest image ID in the group
            parent[max(root_a, root_b)] = min(root_a, root_b)

    # Union exact duplicates first if a hash table is supplied
    if exact_hash_df is not None and hash_col in exact_hash_df.columns:
        for _, grp in exact_hash_df.dropna(subset=[hash_col]).groupby(hash_col):
            grp_ids = grp["id"].astype(str).tolist()
            for img_id in grp_ids[1:]:
                _union(grp_ids[0], img_id)

    # Union all verified near-duplicate pairs
    for pair in duplicate_pairs.itertuples(index=False):
        _union(str(pair.id_a), str(pair.id_b))

    grouped = train_df[["id", "label"]].copy()
    grouped["group_id"] = grouped["id"].astype(str).map(_find)
    group_map = grouped.set_index("id")["group_id"]

    # Sanity check: every verified duplicate pair must belong to the same group
    if len(duplicate_pairs) > 0:
        assert (duplicate_pairs["id_a"].map(group_map) == duplicate_pairs["id_b"].map(group_map)).all()

    group_summary = (
        grouped.groupby("group_id")
        .agg(
            n_images=("id", "size"),
            n_labels=("label", "nunique"),
            labels=("label", lambda s: sorted(s.unique().tolist())),
            image_ids=("id", list),
        )
        .reset_index()
    )
    duplicate_groups = group_summary[group_summary["n_images"] > 1].copy().reset_index(drop=True)
    conflicting_groups = duplicate_groups[duplicate_groups["n_labels"] > 1].copy().reset_index(drop=True)
    return group_map, group_summary, duplicate_groups, conflicting_groups


def cluster_embeddings_kmeans(
    embeddings: np.ndarray,
    image_ids: Sequence[str],
    n_clusters: int = 3,
    seed: int = 42,
    n_init: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run unsupervised K-Means clustering on image embeddings to isolate outliers.

    Args:
        embeddings: 2D float embedding matrix of shape ``(N, D)``.
        image_ids: Sequence of ``N`` string image IDs aligned to ``embeddings``.
        n_clusters: Number of K-Means clusters.
        seed: Random seed passed to ``KMeans``.
        n_init: Number of independent centroid initializations.

    Returns:
        Tuple ``(clusters_df, summary_df)`` with per-image cluster IDs and
        per-cluster counts/percentages.
    """
    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=n_init)
    cluster_labels = kmeans.fit_predict(embeddings)
    clusters_df = pd.DataFrame({"id": [str(i) for i in image_ids], "cluster": cluster_labels.astype(int)})

    counts = clusters_df["cluster"].value_counts().sort_index()
    summary_df = pd.DataFrame(
        {
            "count": counts,
            "percentage": (counts / len(clusters_df) * 100.0).round(2),
        }
    )
    summary_df.index.name = "cluster"
    return clusters_df, summary_df


def show_cluster_samples(
    data_dir: Path,
    clusters_df: pd.DataFrame,
    split: str = "train",
    samples_per_cluster: int = 32,
    cols: int = 8,
    seed: int = 42,
) -> None:
    """Plot a grid of random representative images for every K-Means cluster.

    Args:
        data_dir: Root directory containing the split image folder.
        clusters_df: DataFrame containing ``'id'`` and ``'cluster'`` columns.
        split: Split subfolder name containing the images.
        samples_per_cluster: Maximum random samples displayed per cluster.
        cols: Number of columns per cluster figure.
        seed: Random seed for reproducible sampling.

    Returns:
        None.
    """
    for cluster_id in sorted(clusters_df["cluster"].unique().tolist()):
        cluster_images = clusters_df[clusters_df["cluster"] == cluster_id]
        n_draw = min(samples_per_cluster, len(cluster_images))
        sampled = cluster_images.sample(n=n_draw, random_state=seed)
        show_image_grid(
            data_dir,
            sampled["id"].tolist(),
            split=split,
            cols=cols,
            figsize_per_tile=2.25,
            suptitle=f"Cluster {cluster_id} — {len(cluster_images)} Images (showing {n_draw})",
        )


def create_stratified_group_folds(
    train_manifest: pd.DataFrame,
    train_stats: pd.DataFrame,
    alien_ids: Sequence[str],
    n_splits: int = 5,
    num_classes: int = 10,
    image_size: int = 256,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build leakage-free StratifiedGroupKFold splits after global exclusions.

    Excludes structurally invalid images, K-Means alien intruders, and exact-MD5
    duplicates/conflicts globally, then partitions the retained images while
    keeping every duplicate ``group_id`` strictly inside one fold.

    Args:
        train_manifest: Labeled training manifest containing ``'id'``, ``'label'``,
            and ``'group_id'``.
        train_stats: Image integrity/metadata table containing ``'readable'``,
            ``'width'``, ``'height'``, ``'mode'``, and ``'md5'``.
        alien_ids: Sequence of globally excluded alien/intruder image IDs.
        n_splits: Number of cross-validation folds.
        num_classes: Expected number of distinct target classes.
        image_size: Expected square pixel dimension for valid RGB images.
        seed: Random seed passed to ``StratifiedGroupKFold``.

    Returns:
        Tuple ``(folds_df, global_exclusions, fold_distribution)``.
    """
    # 1. Exclude structurally invalid images first
    invalid_mask = (
        (~train_stats["readable"])
        | (train_stats["width"] != image_size)
        | (train_stats["height"] != image_size)
        | (train_stats["mode"] != "RGB")
    )
    exclusions: list[dict[str, str]] = [
        {"id": str(img_id), "reason": "invalid_image"}
        for img_id in train_stats.loc[invalid_mask, "id"]
    ]
    already_out = {e["id"] for e in exclusions}

    # 2. Exclude K-Means-identified alien intruders
    alien_set = {str(i) for i in alien_ids}
    exclusions.extend(
        {"id": img_id, "reason": "alien_intruder"}
        for img_id in sorted(alien_set)
        if img_id not in already_out
    )
    excluded_ids = {e["id"] for e in exclusions}

    # Merge exact MD5 hashes onto the retained manifest
    ref = train_manifest[~train_manifest["id"].isin(excluded_ids)].merge(
        train_stats[["id", "md5"]], on="id", how="left", validate="one_to_one"
    )
    assert ref["md5"].notna().all(), "Missing MD5 hashes on retained training images."

    # 3. Handle exact duplicates: conflicting labels -> drop group; same label -> keep first ID
    for _, grp in ref.groupby("md5"):
        if len(grp) == 1:
            continue
        grp_ids = sorted(grp["id"].astype(str).tolist())
        if grp["label"].nunique() > 1:
            exclusions.extend({"id": i, "reason": "exact_duplicate_label_conflict"} for i in grp_ids)
        else:
            exclusions.extend({"id": i, "reason": "redundant_exact_duplicate"} for i in grp_ids[1:])

    global_exclusions = pd.DataFrame(exclusions, columns=["id", "reason"])
    reference_manifest = (
        ref[~ref["id"].isin(global_exclusions["id"])]
        .sort_values("id")
        .reset_index(drop=True)
    )

    assert reference_manifest["id"].is_unique
    assert not reference_manifest["id"].isin(alien_set).any()
    assert reference_manifest["label"].nunique() == num_classes
    assert len(reference_manifest) + len(global_exclusions) == len(train_stats)

    # 4. Build stratified group folds keeping every duplicate group strictly in a single fold
    folds_df = reference_manifest[["id", "label", "group_id"]].copy()
    folds_df["fold"] = -1

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (train_idx, val_idx) in enumerate(
        sgkf.split(X=folds_df, y=folds_df["label"], groups=folds_df["group_id"])
    ):
        folds_df.loc[val_idx, "fold"] = fold
        train_part, val_part = folds_df.iloc[train_idx], folds_df.iloc[val_idx]
        # Verify zero group leakage and full class representation in both splits
        assert set(train_part["group_id"]).isdisjoint(set(val_part["group_id"]))
        assert train_part["label"].nunique() == num_classes
        assert val_part["label"].nunique() == num_classes

    assert folds_df["id"].is_unique
    assert folds_df["fold"].isin(range(n_splits)).all()
    assert (folds_df.groupby("group_id")["fold"].nunique() == 1).all()
    assert set(folds_df["id"]).isdisjoint(alien_set)

    fold_distribution = pd.crosstab(folds_df["label"], folds_df["fold"])
    fold_distribution["Total"] = fold_distribution.sum(axis=1)
    return folds_df, global_exclusions, fold_distribution


def plot_fold_distribution(
    fold_distribution: pd.DataFrame,
    title: str = "Class Distribution Across Folds",
) -> None:
    """Plot an annotated heatmap of sample counts per class across CV folds.

    Args:
        fold_distribution: Crosstab DataFrame indexed by class label with one
            column per fold (optional ``'Total'`` column is ignored).
        title: Plot title string.

    Returns:
        None.
    """
    data = fold_distribution.drop(columns="Total", errors="ignore")
    values = data.to_numpy()

    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    im = ax.imshow(values, cmap="Blues", aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Images")

    ax.set_xticks(range(data.shape[1]), [f"Fold {c}" for c in data.columns])
    ax.set_yticks(range(data.shape[0]), [f"Class {r}" for r in data.index])
    ax.set(title=title, xlabel="Fold", ylabel="Class")
    ax.grid(False)

    threshold = values.max() * 0.55 if values.size else 0.0
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            color = "white" if values[i, j] >= threshold else "#1a1a1a"
            ax.text(j, i, str(int(values[i, j])), ha="center", va="center", color=color, fontsize=10)

    plt.tight_layout()
    plt.show()


def _noise_est_one(item: tuple[Path, str, str, float]) -> dict[str, str | float]:
    """Estimate high-frequency image noise from a Gaussian high-pass residual.

    Args:
        item: Tuple ``(data_dir, split, img_id, sigma)``.

    Returns:
        Dictionary ``{'id': img_id, 'noise_est': float_std}``.
    """
    data_dir, split, img_id, sigma = item
    with Image.open(image_path(data_dir, split, img_id)) as im:
        gray = np.asarray(im.convert("L"), dtype=np.float32)
    residual = gray - gaussian_filter(gray, sigma=sigma)
    return {"id": img_id, "noise_est": float(residual.std())}


def compute_noise_estimates(
    data_dir: Path,
    ids: Sequence[str],
    split: str = "train",
    sigma: float = 0.8,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """Compute high-pass residual noise estimates in parallel across images.

    Args:
        data_dir: Root directory containing the split image folder.
        ids: Sequence of string image IDs to evaluate.
        split: Split subfolder name containing the images.
        sigma: Gaussian smoothing standard deviation used for high-pass subtraction.
        max_workers: Thread pool worker count; defaults to ``min(8, cpu_count)``.

    Returns:
        DataFrame with columns ``['id', 'noise_est']``.
    """
    items = [(data_dir, split, str(img_id), sigma) for img_id in ids]
    workers = max_workers if max_workers is not None else min(8, os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_noise_est_one, items))
    return pd.DataFrame(records)


def build_cleaning_decisions(
    folds_df: pd.DataFrame,
    global_exclusions: pd.DataFrame,
    photometric_df: pd.DataFrame,
    n_folds: int = 5,
    noise_quantile: float = 0.95,
    brightness_quantile: float = 0.95,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute fold-specific train-only cleaning thresholds and quality flags.

    Thresholds for ``high_noise`` and ``high_brightness`` and duplicate
    ``label_conflict`` flags are derived strictly on ``fold != f`` so fixed
    validation folds never leak or change.

    Args:
        folds_df: Fold assignments DataFrame with ``'id'``, ``'label'``, ``'group_id'``,
            and ``'fold'``.
        global_exclusions: Globally excluded IDs DataFrame with ``'id'`` and ``'reason'``.
        photometric_df: Per-image stats table containing ``'id'``, ``'brightness'``,
            and ``'noise_est'``.
        n_folds: Number of cross-validation folds.
        noise_quantile: Upper quantile threshold in ``(0, 1)`` for ``high_noise``.
        brightness_quantile: Upper quantile threshold in ``(0, 1)`` for ``high_brightness``.

    Returns:
        Tuple ``(data_quality, cleaning_thresholds, cleaning_summary)``.
    """
    quality_records: list[dict] = [
        {
            "id": str(r.id),
            "issue": str(r.reason),
            "decision": "exclude",
            "scope": "global",
            "fold": None,
        }
        for r in global_exclusions.itertuples(index=False)
    ]
    threshold_records: list[dict] = []
    summary_records: list[dict] = []

    cleaning_df = folds_df.merge(
        photometric_df[["id", "brightness", "noise_est"]],
        on="id",
        how="left",
        validate="one_to_one",
    )
    assert cleaning_df[["brightness", "noise_est"]].notna().all().all(), (
        "Missing brightness or noise_est values in cleaning_df."
    )

    for fold in range(n_folds):
        # Compute thresholds strictly on the training split of this fold so validation never leaks
        fold_train = cleaning_df[cleaning_df["fold"] != fold].copy()

        noise_thr = float(fold_train["noise_est"].quantile(noise_quantile))
        bright_thr = float(fold_train["brightness"].quantile(brightness_quantile))
        high_noise = fold_train[fold_train["noise_est"] > noise_thr]
        high_brightness = fold_train[fold_train["brightness"] > bright_thr]

        # Flag duplicate groups within this training fold that carry conflicting class labels
        labels_per_group = fold_train.groupby("group_id")["label"].nunique()
        conflict_group_ids = labels_per_group[labels_per_group > 1].index
        label_conflicts = fold_train[fold_train["group_id"].isin(conflict_group_ids)]

        flags = {
            "high_noise": high_noise,
            "high_brightness": high_brightness,
            "label_conflict": label_conflicts,
        }
        for issue, subset in flags.items():
            for img_id in subset["id"]:
                quality_records.append(
                    {
                        "id": str(img_id),
                        "issue": issue,
                        "decision": "flag",
                        "scope": "train_only",
                        "fold": fold,
                    }
                )

        flagged_ids = set(high_noise["id"]) | set(high_brightness["id"]) | set(label_conflicts["id"])
        threshold_records.append(
            {
                "fold": fold,
                "noise_threshold": noise_thr,
                "brightness_threshold": bright_thr,
            }
        )
        summary_records.append(
            {
                "fold": fold,
                "train_images": len(fold_train),
                "high_noise": len(high_noise),
                "high_brightness": len(high_brightness),
                "label_conflict": len(label_conflicts),
                "total_flagged": len(flagged_ids),
                "remaining_if_all_removed": len(fold_train) - len(flagged_ids),
            }
        )

    data_quality = pd.DataFrame(quality_records)
    data_quality["fold"] = data_quality["fold"].astype("Int64")
    cleaning_thresholds = pd.DataFrame(threshold_records)
    cleaning_summary = pd.DataFrame(summary_records)

    # Guardrail: a validation image must never carry a train_only flag for its own fold
    for fold in range(n_folds):
        val_ids = set(folds_df.loc[folds_df["fold"] == fold, "id"])
        fold_flags = set(
            data_quality.loc[
                (data_quality["scope"] == "train_only") & (data_quality["fold"] == fold), "id"
            ]
        )
        assert val_ids.isdisjoint(fold_flags), f"Validation leakage detected in fold {fold}."

    return data_quality, cleaning_thresholds, cleaning_summary


def export_cleaned_dataset(
    metadata_dir: Path,
    train_manifest: pd.DataFrame,
    test_df: pd.DataFrame,
    image_stats_df: pd.DataFrame,
    candidate_pairs: pd.DataFrame,
    duplicate_pairs: pd.DataFrame,
    duplicate_groups: pd.DataFrame,
    conflicting_groups: pd.DataFrame,
    global_exclusions: pd.DataFrame,
    folds_df: pd.DataFrame,
    data_quality: pd.DataFrame,
    cleaning_thresholds: pd.DataFrame,
    cleaning_summary: pd.DataFrame,
    alien_ids: Sequence[str],
    config_params: dict,
) -> tuple[dict, dict]:
    """Validate final cleaning invariants and export versioned CSV/JSON metadata.

    Asserts partition completeness, zero group/validation leakage, and alien
    exclusion before writing all metadata tables alongside SHA-256 checksums.

    Args:
        metadata_dir: Destination directory for exported CSV and JSON artifacts.
        train_manifest: Full training manifest DataFrame.
        test_df: Test index DataFrame in submission order.
        image_stats_df: Per-image photometric and noise statistics table.
        candidate_pairs: All screened duplicate candidate pairs.
        duplicate_pairs: Verified near-duplicate pairs table.
        duplicate_groups: Multi-image duplicate groups summary.
        conflicting_groups: Subset of duplicate groups with conflicting labels.
        global_exclusions: Globally excluded IDs and reasons.
        folds_df: Final stratified group fold assignments.
        data_quality: Global exclusion and fold-specific ``train_only`` flags table.
        cleaning_thresholds: Per-fold photometric cutoff values.
        cleaning_summary: Per-fold cleaning impact counts.
        alien_ids: Globally excluded alien intruder IDs.
        config_params: Hyperparameter dictionary serialized into ``data_version.json``.

    Returns:
        Tuple ``(data_config, eda_summary)`` matching the exported JSON files.
    """
    out_dir = Path(metadata_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_folds = int(config_params["n_folds"])
    alien_set = {str(i) for i in alien_ids}

    # Final uniqueness and partition integrity checks
    assert train_manifest["id"].is_unique
    assert test_df["id"].is_unique
    assert folds_df["id"].is_unique
    assert global_exclusions["id"].is_unique

    original_ids = set(train_manifest["id"])
    reference_ids = set(folds_df["id"])
    excluded_ids = set(global_exclusions["id"])
    assert reference_ids.isdisjoint(excluded_ids)
    assert reference_ids | excluded_ids == original_ids
    assert alien_set.issubset(excluded_ids)
    assert reference_ids.isdisjoint(alien_set)

    assert folds_df["fold"].isin(range(n_folds)).all()
    assert (folds_df.groupby("group_id")["fold"].nunique() == 1).all()

    # Verify every fold's train_only flags lie strictly inside that fold's training split
    for fold in range(n_folds):
        train_ids = set(folds_df.loc[folds_df["fold"] != fold, "id"])
        val_ids = set(folds_df.loc[folds_df["fold"] == fold, "id"])
        fold_flags = set(
            data_quality.loc[
                (data_quality["scope"] == "train_only") & (data_quality["fold"] == fold), "id"
            ]
        )
        assert train_ids.isdisjoint(val_ids)
        assert fold_flags.issubset(train_ids)

    # Enrich manifest and test index with relative paths and export status flags
    final_train_manifest = train_manifest.copy()
    final_train_manifest["relative_path"] = "train/" + final_train_manifest["id"].astype(str) + ".png"
    final_train_manifest["global_excluded"] = final_train_manifest["id"].isin(excluded_ids)

    test_index = test_df[["id"]].copy()
    test_index["relative_path"] = "test/" + test_index["id"].astype(str) + ".png"

    final_duplicate_pairs = duplicate_pairs.copy()
    final_duplicate_pairs["status"] = "grouped_candidate"

    output_tables: dict[str, pd.DataFrame] = {
        "train_manifest.csv": final_train_manifest,
        "test_index.csv": test_index,
        "image_stats.csv": image_stats_df,
        "duplicate_pairs.csv": final_duplicate_pairs,
        "duplicate_groups.csv": duplicate_groups,
        "global_exclusions.csv": global_exclusions,
        "folds.csv": folds_df,
        "data_quality.csv": data_quality,
        "cleaning_thresholds.csv": cleaning_thresholds,
        "cleaning_summary.csv": cleaning_summary,
    }
    for filename, table in output_tables.items():
        table.to_csv(out_dir / filename, index=False)

    # Record pipeline settings and SHA-256 digests of every exported CSV table
    data_config = dict(config_params)
    data_config["metadata_hashes"] = {
        filename: hashlib.sha256((out_dir / filename).read_bytes()).hexdigest()
        for filename in output_tables
    }
    (out_dir / "data_version.json").write_text(json.dumps(data_config, indent=4) + "\n", encoding="utf-8")

    eda_summary = {
        "original_train_images": len(final_train_manifest),
        "test_images": len(test_index),
        "alien_images": len(alien_set),
        "global_exclusions": len(global_exclusions),
        "reference_images": len(folds_df),
        "duplicate_candidate_pairs": len(candidate_pairs),
        "selected_duplicate_pairs": len(final_duplicate_pairs),
        "duplicate_groups": len(duplicate_groups),
        "conflicting_groups": len(conflicting_groups),
        "fold_sizes": {
            str(fold): int(n) for fold, n in folds_df["fold"].value_counts().sort_index().items()
        },
        "class_counts": {
            str(label): int(n) for label, n in folds_df["label"].value_counts().sort_index().items()
        },
    }
    (out_dir / "eda_summary.json").write_text(json.dumps(eda_summary, indent=4) + "\n", encoding="utf-8")
    return data_config, eda_summary


# ---------------------------------------------------------------------------
# PyTorch training, validation, and early-stopping engine
# ---------------------------------------------------------------------------


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Select the active PyTorch compute device for training and inference.

    Enables ``torch.backends.cudnn.benchmark`` automatically when CUDA is selected.

    Args:
        prefer_cuda: If True, use CUDA when available; otherwise force CPU.

    Returns:
        Selected ``torch.device`` (``'cuda'`` or ``'cpu'``).
    """
    if prefer_cuda and torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        return torch.device("cuda")
    return torch.device("cpu")


def weights_path(models_dir: Path | str, name: str) -> Path:
    """Build a sanitized ``.pt`` checkpoint path for an experiment name.

    Creates ``models_dir`` if it does not already exist.

    Args:
        models_dir: Destination directory for model weight files.
        name: Human-readable experiment identifier converted into a lowercase slug.

    Returns:
        ``Path`` pointing to ``models_dir / f'{slug}.pt'``.

    Raises:
        ValueError: If ``name`` contains no alphanumeric characters.
    """
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    if not slug:
        raise ValueError(f"Cannot build a valid checkpoint filename from {name!r}.")
    return out_dir / f"{slug}.pt"


def compute_score(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    metric: str = "weighted_f1",
) -> float:
    """Compute the monitored classification score for training or validation.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels.
        metric: Score identifier in ``VALID_METRICS`` (``'weighted_f1'``,
            ``'macro_f1'``, or ``'accuracy'``).

    Returns:
        Scalar float metric value in ``[0.0, 1.0]``.

    Raises:
        ValueError: If ``metric`` is not in ``VALID_METRICS``.
    """
    if metric == "weighted_f1":
        return float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    if metric == "macro_f1":
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    raise ValueError(f"Unknown metric {metric!r}. Valid choices: {list(VALID_METRICS)}.")


def compute_classification_metrics(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
) -> dict[str, float]:
    """Compute a full dictionary of classification metrics without printing.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels.

    Returns:
        Dictionary containing ``accuracy``, ``precision_macro``, ``recall_macro``,
        ``f1_macro``, and ``f1_weighted``.
    """
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def _unpack_labeled_batch(batch: tuple) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract ``(images, labels)`` from a labeled DataLoader batch tuple.

    Supports standard ``(x, y)``, weighted ``(x, y, w)``, OOF ``(x, y, ids)``,
    and ``(x, y, w, ids)`` batches.

    Args:
        batch: Tuple yielded by a labeled PyTorch ``DataLoader``.

    Returns:
        Tuple ``(images, labels)`` of batch tensors.

    Raises:
        ValueError: If ``batch`` contains fewer than two elements.
    """
    if len(batch) < 2:
        raise ValueError(f"Expected labeled batch of length >= 2; got {len(batch)}.")
    return batch[0], batch[1]


def _unpack_training_batch(
    batch: tuple,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Extract ``(images, labels, sample_weights)`` from a training DataLoader batch.

    Detects optional per-sample float weights in ``batch[2]`` while ignoring
    non-tensor metadata such as string sample IDs.

    Args:
        batch: Tuple yielded by a training PyTorch ``DataLoader``.

    Returns:
        Tuple ``(images, labels, sample_weights_or_none)``.

    Raises:
        ValueError: If ``batch`` contains fewer than two elements.
    """
    if len(batch) < 2:
        raise ValueError(f"Expected training batch of length >= 2; got {len(batch)}.")
    weights = batch[2] if (len(batch) >= 3 and isinstance(batch[2], torch.Tensor)) else None
    return batch[0], batch[1], weights


def _compute_weighted_loss(
    criterion: nn.Module,
    logits: torch.Tensor,
    targets: torch.Tensor,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute scalar batch loss with optional per-sample weights.

    Falls back directly to ``criterion(logits, targets)`` when ``sample_weights``
    is ``None``. For ``nn.CrossEntropyLoss`` with sample weights, computes exact
    per-sample cross-entropy (preserving class ``weight``, ``ignore_index``, and
    ``label_smoothing``) normalized by total effective weight.

    Args:
        criterion: Loss module (typically ``nn.CrossEntropyLoss``).
        logits: Predicted raw class logits of shape ``(B, C)``.
        targets: Ground-truth or pseudo-label class indices of shape ``(B,)``.
        sample_weights: Optional non-negative per-sample weight tensor of shape ``(B,)``.

    Returns:
        Scalar loss tensor ready for backpropagation.

    Raises:
        ValueError: If ``sample_weights`` is provided for an unsupported criterion
            that does not emit per-sample losses.
    """
    if sample_weights is None:
        return criterion(logits, targets)

    if isinstance(criterion, nn.CrossEntropyLoss):
        per_sample = F.cross_entropy(
            logits,
            targets,
            weight=criterion.weight,
            ignore_index=criterion.ignore_index,
            reduction="none",
            label_smoothing=criterion.label_smoothing,
        )
        w = sample_weights.to(device=logits.device, dtype=per_sample.dtype)
        if criterion.weight is not None:
            class_w = criterion.weight.to(device=logits.device, dtype=per_sample.dtype)[targets]
            denom = (class_w * w).sum().clamp_min(1e-8)
        else:
            denom = w.sum().clamp_min(1e-8)
        return (per_sample * w).sum() / denom

    raw_loss = criterion(logits, targets)
    if raw_loss.ndim == 1 and raw_loss.shape[0] == targets.shape[0]:
        w = sample_weights.to(device=logits.device, dtype=raw_loss.dtype)
        return (raw_loss * w).sum() / w.sum().clamp_min(1e-8)
    raise ValueError(
        f"Sample weights require nn.CrossEntropyLoss or a criterion returning per-sample (B,) losses; "
        f"got {type(criterion).__name__} returning shape {tuple(raw_loss.shape)}."
    )


def plot_history(
    history: dict,
    max_epochs: int | None = None,
    title: str | None = None,
    save_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Plot training and validation loss and monitored metric curves.

    Draws a dashed vertical marker at ``history['best_epoch']`` when present and
    optionally saves the figure to disk for headless runs.

    Args:
        history: Training history dictionary returned by ``fit()``.
        max_epochs: Optional upper x-axis limit (clamped to at least 2).
        title: Optional figure super-title.
        save_path: Optional file path where the rendered PNG is saved.
        show: If True, call ``plt.show()``; otherwise close the figure quietly.

    Returns:
        None.

    Raises:
        ValueError: If ``history`` contains no ``'train_*'`` series.
    """
    metrics = [key.removeprefix("train_") for key in history if key.startswith("train_")]
    if not metrics:
        raise ValueError("History dictionary does not contain any 'train_*' series.")

    fig, axes = plt.subplots(1, len(metrics), figsize=(8 * len(metrics), 4.5), squeeze=False)
    epochs = range(1, len(history["train_loss"]) + 1)
    x_max = max(2, max_epochs or len(epochs))

    for ax, metric_name in zip(axes.flat, metrics):
        ax.plot(epochs, history[f"train_{metric_name}"], color=PALETTE[0], label="Training")
        ax.plot(epochs, history[f"val_{metric_name}"], color=PALETTE[1], label="Validation")
        if "best_epoch" in history:
            ax.axvline(
                history["best_epoch"],
                color="#898781",
                linestyle="--",
                linewidth=1.2,
                label=f"Best epoch ({history['best_epoch']})",
            )
        ax.set(
            title=METRIC_LABELS.get(metric_name, metric_name),
            xlabel="Epoch",
            xlim=(1, x_max),
        )
        ax.legend()

    if title:
        fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    metric: str = "weighted_f1",
    max_grad_norm: float | None = None,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Run one training epoch with CUDA mixed precision and optional gradient clipping.

    Args:
        model: PyTorch classifier switched into ``.train()`` mode.
        loader: Labeled training ``DataLoader``.
        criterion: Loss module accepting ``(logits, targets)``.
        optimizer: Optimizer updating trainable parameters.
        scaler: ``torch.amp.GradScaler`` (active only when ``device.type == 'cuda'``).
        device: Target compute device.
        metric: Classification score key in ``VALID_METRICS``.
        max_grad_norm: Optional global gradient norm cap applied after unscaling.
        max_batches: Optional batch cap for quick dry runs.

    Returns:
        Tuple ``(mean_loss, score)`` computed over all processed samples.

    Raises:
        ValueError: If ``loader`` yields zero samples.
    """
    model.train()
    use_amp = device.type == "cuda"
    non_blocking = use_amp

    total_loss = 0.0
    n_samples = 0
    targets: list[torch.Tensor] = []
    preds: list[torch.Tensor] = []

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        x, y, sample_weights = _unpack_training_batch(batch)
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)
        if sample_weights is not None:
            sample_weights = sample_weights.to(device, non_blocking=non_blocking)

        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = _compute_weighted_loss(criterion, logits, y, sample_weights)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if max_grad_norm is not None:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()

        batch_size = x.size(0)
        total_loss += float(loss.item()) * batch_size
        n_samples += batch_size
        targets.append(y.detach().cpu())
        preds.append(logits.detach().argmax(dim=1).cpu())

    if n_samples == 0:
        raise ValueError("Training DataLoader yielded 0 samples.")
    y_true = torch.cat(targets).numpy()
    y_pred = torch.cat(preds).numpy()
    return total_loss / n_samples, compute_score(y_true, y_pred, metric=metric)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    metric: str = "weighted_f1",
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Evaluate a model on a labeled loader without computing gradients.

    Args:
        model: PyTorch classifier switched into ``.eval()`` mode.
        loader: Labeled validation/evaluation ``DataLoader``.
        criterion: Loss module accepting ``(logits, targets)``.
        device: Target compute device.
        metric: Classification score key in ``VALID_METRICS``.
        max_batches: Optional batch cap for quick dry runs.

    Returns:
        Tuple ``(mean_loss, score)`` computed over all evaluated samples.

    Raises:
        ValueError: If ``loader`` yields zero samples.
    """
    model.eval()
    use_amp = device.type == "cuda"
    non_blocking = use_amp

    total_loss = 0.0
    n_samples = 0
    targets: list[torch.Tensor] = []
    preds: list[torch.Tensor] = []

    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=use_amp):
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x, y = _unpack_labeled_batch(batch)
            x = x.to(device, non_blocking=non_blocking)
            y = y.to(device, non_blocking=non_blocking)
            logits = model(x)
            loss = criterion(logits, y)

            batch_size = x.size(0)
            total_loss += float(loss.item()) * batch_size
            n_samples += batch_size
            targets.append(y.cpu())
            preds.append(logits.argmax(dim=1).cpu())

    if n_samples == 0:
        raise ValueError("Evaluation DataLoader yielded 0 samples.")
    y_true = torch.cat(targets).numpy()
    y_pred = torch.cat(preds).numpy()
    return total_loss / n_samples, compute_score(y_true, y_pred, metric=metric)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    metric: str = "weighted_f1",
    patience: int = 0,
    scheduler: object | None = None,
    max_grad_norm: float | None = None,
    restore_best: bool | None = None,
    verbose: int = 10,
    live: int = 0,
    callback: Callable[[nn.Module, int], None] | None = None,
    max_batches: int | None = None,
) -> dict:
    """Train ``model`` for up to ``epochs`` epochs with mixed precision and optional early stopping.

    With ``patience > 0`` (or ``restore_best=True``), restores the best validation ``state_dict``
    monitored on ``metric`` (default: ``'weighted_f1'``). Supports optional LR scheduling,
    per-epoch ``callback(model, epoch)`` hooks, and live notebook curve updates via ``live``.
    """
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1; got {epochs}.")
    if metric not in VALID_METRICS:
        raise ValueError(f"Unknown metric {metric!r}. Valid choices: {list(VALID_METRICS)}.")

    should_restore = (patience > 0) if restore_best is None else bool(restore_best)
    history: dict = {
        "metric": metric,
        "train_loss": [],
        "val_loss": [],
        f"train_{metric}": [],
        f"val_{metric}": [],
        "lr": [],
    }
    best_score = -np.inf
    best_state: dict[str, torch.Tensor] | None = None
    wait = 0
    log: list[str] = []
    start = time.time()

    scaler = torch.amp.GradScaler(device.type, enabled=(device.type == "cuda"))

    for epoch in range(1, epochs + 1):
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_loss, train_score = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            device,
            metric=metric,
            max_grad_norm=max_grad_norm,
            max_batches=max_batches,
        )
        val_loss, val_score = evaluate(
            model,
            val_loader,
            criterion,
            device,
            metric=metric,
            max_batches=max_batches,
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history[f"train_{metric}"].append(train_score)
        history[f"val_{metric}"].append(val_score)
        history["lr"].append(current_lr)

        if callback is not None:
            callback(model, epoch)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                monitored = val_loss if scheduler.mode == "min" else val_score
                scheduler.step(monitored)
            else:
                scheduler.step()

        if val_score > best_score:
            best_score = val_score
            wait = 0
            history["best_epoch"] = epoch
            history["best_val_score"] = float(best_score)
            if should_restore:
                best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1

        stop = patience > 0 and wait >= patience
        is_due = lambda every: every > 0 and (epoch == 1 or epoch % every == 0 or epoch == epochs or stop)

        if is_due(verbose):
            log.append(
                f"Epoch {epoch:3d}/{epochs} | Train: loss {train_loss:.4f}, {metric} {train_score:.4f} | "
                f"Val: loss {val_loss:.4f}, {metric} {val_score:.4f} | lr {current_lr:.2e}"
            )
            if not live:
                print(log[-1])

        if is_due(live):
            try:
                from IPython.display import clear_output

                clear_output(wait=True)
            except ImportError:
                pass
            plot_history(history, max_epochs=epochs)
            if log:
                print("\n".join(log))

        if stop:
            if verbose:
                print(f"Early stopping at epoch {epoch} (patience={patience})")
            break

    if should_restore and best_state is not None:
        model.load_state_dict(best_state)

    history["seconds"] = time.time() - start
    if verbose:
        kept = "best weights restored" if should_restore else "last-epoch weights kept"
        print(f"Best epoch {history['best_epoch']} | val {metric} {best_score:.4f} ({kept})")
    return history


# ---------------------------------------------------------------------------
# Inference (with TTA), checkpoint I/O, gradient histograms, and comparisons
# ---------------------------------------------------------------------------


def _unpack_inference_batch(
    batch: object,
) -> tuple[torch.Tensor, torch.Tensor | None, list[str] | None]:
    """Unpack images alongside optional labels and string IDs from a DataLoader batch.

    Supports ``x``, ``(x,)``, ``(x, y)``, ``(x, ids)``, and ``(x, y, ids)`` batch
    structures produced by ``StarImageDataset``.

    Args:
        batch: Raw tensor or tuple/list yielded by a PyTorch ``DataLoader``.

    Returns:
        Tuple ``(images, labels_or_none, ids_or_none)``.

    Raises:
        ValueError: If ``batch`` has an unsupported container type or tuple length.
    """
    if isinstance(batch, torch.Tensor):
        return batch, None, None
    if not isinstance(batch, (tuple, list)):
        raise ValueError(f"Unsupported batch type {type(batch).__name__}.")
    if len(batch) == 1:
        return batch[0], None, None
    if len(batch) == 2:
        x, second = batch
        if isinstance(second, torch.Tensor):
            return x, second, None
        return x, None, [str(item) for item in second]
    if len(batch) == 3:
        x, y, ids = batch
        return x, y, [str(item) for item in ids]
    raise ValueError(f"Unsupported batch tuple length: {len(batch)}.")


def predict_logits(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta_mode: str = "none",
    max_batches: int | None = None,
    log_polar: bool = False,
) -> dict[str, np.ndarray | list[str] | None]:
    """Run inference collecting raw class logits (averaged across optional TTA views).

    Args:
        model: Trained PyTorch classifier emitting raw class logits.
        loader: Labeled or unlabeled ``DataLoader``.
        device: Active PyTorch compute device.
        tta_mode: Deterministic TTA symmetry mode forwarded to ``get_tta_views()``.
        max_batches: Optional batch cap for fast smoke tests.
        log_polar: If True, use symmetry-exact log-polar TTA views along ``dim=-2``.

    Returns:
        Dictionary containing ``'logits'`` (``(N, C)`` float32), ``'probs'``
        (``(N, C)`` float32 at ``T = 1.0``), ``'preds'`` (``(N,)`` int64),
        ``'labels'`` (``(N,)`` int64 or ``None``), and ``'ids'`` (``list[str]`` or ``None``).

    Raises:
        ValueError: If ``loader`` yields zero samples or ``model`` returns non-2D outputs.
    """
    from noisy_star_image_classifier.dataset import get_tta_views

    model.eval()
    use_amp = device.type == "cuda"
    non_blocking = use_amp

    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_ids: list[str] = []

    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=use_amp):
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x, y, ids = _unpack_inference_batch(batch)
            x = x.to(device, non_blocking=non_blocking)

            views = get_tta_views(x, mode=tta_mode, log_polar=log_polar)
            view_logits = [model(view).float() for view in views]
            mean_logits = torch.stack(view_logits, dim=0).mean(dim=0)
            all_logits.append(mean_logits.cpu())
            if y is not None:
                all_labels.append(y.cpu())
            if ids is not None:
                all_ids.extend(ids)

    if not all_logits:
        raise ValueError("Inference DataLoader yielded 0 samples.")

    logits_t = torch.cat(all_logits, dim=0)
    if logits_t.ndim != 2:
        raise ValueError(f"Expected 2D logits tensor (N, C); got shape {tuple(logits_t.shape)}.")
    probs_t = torch.softmax(logits_t, dim=1)
    logits_np = logits_t.numpy().astype(np.float32, copy=False)
    probs_np = probs_t.numpy().astype(np.float32, copy=False)
    preds_np = probs_np.argmax(axis=1).astype(np.int64, copy=False)
    labels_np = torch.cat(all_labels, dim=0).numpy().astype(np.int64, copy=False) if all_labels else None
    return {
        "logits": logits_np,
        "probs": probs_np,
        "preds": preds_np,
        "labels": labels_np,
        "ids": all_ids if all_ids else None,
    }


def predict_proba(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta_mode: str = "none",
    max_batches: int | None = None,
    temperature: float = 1.0,
    log_polar: bool = False,
) -> dict[str, np.ndarray | list[str] | None]:
    """Run inference (with optional deterministic TTA and temperature scaling) on a DataLoader.

    Returns a dictionary containing:
      - ``'probs'``: ``(N, C)`` float32 class probabilities.
      - ``'preds'``: ``(N,)`` int64 argmax class predictions.
      - ``'labels'``: ``(N,)`` int64 ground-truth labels (or ``None`` if unlabeled).
      - ``'ids'``: ``list[str]`` sample IDs (or ``None`` if loader does not yield IDs).

    Args:
        model: Trained PyTorch classifier or ``Ensemble``.
        loader: Labeled or unlabeled ``DataLoader``.
        device: Active PyTorch compute device.
        tta_mode: Deterministic TTA symmetry mode forwarded to ``get_tta_views()``.
        max_batches: Optional batch cap for smoke tests.
        temperature: Positive softmax temperature divisor (default ``1.0``).
        log_polar: If True, use symmetry-exact log-polar TTA views along ``dim=-2``.

    Returns:
        Dictionary of ``probs``, ``preds``, ``labels``, and ``ids``.

    Raises:
        ValueError: If ``temperature`` is invalid, non-1.0 temperature is passed
            to a probability-only ensemble, or ``loader`` yields zero samples.
    """
    from noisy_star_image_classifier.dataset import get_tta_views

    temp_val = float(temperature)
    if not np.isfinite(temp_val) or temp_val <= 0.0:
        raise ValueError(f"temperature must be finite and > 0.0; got {temperature!r}.")

    model.eval()
    use_amp = device.type == "cuda"
    non_blocking = use_amp
    has_proba_method = callable(getattr(model, "predict_proba", None))
    if has_proba_method and temp_val != 1.0:
        raise ValueError(
            "Non-unit temperature scaling in predict_proba() requires a logit-emitting model."
        )

    all_probs: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    all_ids: list[str] = []

    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=use_amp):
        for batch_idx, batch in enumerate(loader):
            if max_batches is not None and batch_idx >= max_batches:
                break
            x, y, ids = _unpack_inference_batch(batch)
            x = x.to(device, non_blocking=non_blocking)

            views = get_tta_views(x, mode=tta_mode, log_polar=log_polar)
            view_probs: list[torch.Tensor] = []
            for view in views:
                if has_proba_method:
                    probs_v = model.predict_proba(view).float()
                else:
                    logits_v = model(view).float()
                    probs_v = torch.softmax(logits_v / temp_val, dim=1)
                view_probs.append(probs_v)

            mean_probs = torch.stack(view_probs, dim=0).mean(dim=0)
            all_probs.append(mean_probs.cpu())
            if y is not None:
                all_labels.append(y.cpu())
            if ids is not None:
                all_ids.extend(ids)

    if not all_probs:
        raise ValueError("Inference DataLoader yielded 0 samples.")

    probs_np = torch.cat(all_probs, dim=0).numpy().astype(np.float32, copy=False)
    preds_np = probs_np.argmax(axis=1).astype(np.int64, copy=False)
    labels_np = torch.cat(all_labels, dim=0).numpy().astype(np.int64, copy=False) if all_labels else None
    return {
        "probs": probs_np,
        "preds": preds_np,
        "labels": labels_np,
        "ids": all_ids if all_ids else None,
    }


def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    tta_mode: str = "none",
    max_batches: int | None = None,
    log_polar: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ground-truth and predicted class labels for a labeled DataLoader.

    Args:
        model: Trained PyTorch classifier or ``Ensemble``.
        loader: Labeled ``DataLoader`` yielding ``(x, y)`` or ``(x, y, ids)``.
        device: Target compute device.
        tta_mode: Deterministic TTA preset forwarded to ``predict_proba()``.
        max_batches: Optional batch cap for dry runs.
        log_polar: If True, use symmetry-exact log-polar TTA views along ``dim=-2``.

    Returns:
        Tuple ``(y_true, y_pred)`` of 1D int64 NumPy arrays.

    Raises:
        ValueError: If ``loader`` does not yield ground-truth labels.
    """
    result = predict_proba(
        model,
        loader,
        device,
        tta_mode=tta_mode,
        max_batches=max_batches,
        log_polar=log_polar,
    )
    if result["labels"] is None:
        raise ValueError("predict() requires a labeled DataLoader; use predict_proba() for unlabeled test data.")
    return result["labels"], result["preds"]


def evaluate_tta_modes(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    modes: Sequence[str] = ("none", "mirror", "flips", "rot90", "d4"),
    metric: str = "weighted_f1",
    max_batches: int | None = None,
    log_polar: bool = False,
) -> pd.Series:
    """Benchmark deterministic TTA presets on a labeled validation DataLoader.

    Args:
        model: Trained PyTorch classifier or ``Ensemble``.
        loader: Labeled validation ``DataLoader``.
        device: Target compute device.
        modes: Sequence of TTA preset names in ``VALID_TTA_MODES``.
        metric: Monitored evaluation score key in ``VALID_METRICS``.
        max_batches: Optional batch cap for quick tests.
        log_polar: If True, evaluate symmetry-exact log-polar TTA views.

    Returns:
        ``pd.Series`` indexed by TTA mode containing validation scores.
    """
    scores: dict[str, float] = {}
    for mode in modes:
        y_true, y_pred = predict(
            model,
            loader,
            device,
            tta_mode=mode,
            max_batches=max_batches,
            log_polar=log_polar,
        )
        scores[mode] = compute_score(y_true, y_pred, metric=metric)
    return pd.Series(scores, name=f"Validation {METRIC_LABELS.get(metric, metric)}")


def save_checkpoint(
    path: Path | str,
    model: nn.Module,
    config: dict | None = None,
    metrics: dict | None = None,
    history: dict | None = None,
    metadata: dict | None = None,
) -> Path:
    """Persist CPU model weights alongside run configuration, metrics, history, and metadata.

    Args:
        path: Output ``.pt`` file path (parent directories are created automatically).
        model: Trained PyTorch model whose ``state_dict`` is saved on CPU.
        config: Optional dictionary of model/data/training hyperparameters.
        metrics: Optional dictionary of evaluation metrics.
        history: Optional training history dictionary returned by ``fit()``.
        metadata: Optional dictionary of code-version and runtime environment metadata
            (e.g., returned by ``collect_run_metadata()``).

    Returns:
        Resolved ``Path`` of the saved checkpoint file.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload = {
        "state_dict": cpu_state,
        "config": dict(config) if config is not None else {},
        "metrics": dict(metrics) if metrics is not None else {},
        "history": dict(history) if history is not None else None,
        "metadata": dict(metadata) if metadata is not None else {},
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: Path | str,
    model: nn.Module | None = None,
    device: torch.device | str = "cpu",
    strict: bool = True,
) -> dict:
    """Load a structured checkpoint or raw ``state_dict`` and optionally apply it.

    Args:
        path: Path to a ``.pt`` file created by ``save_checkpoint()`` or ``torch.save()``.
        model: Optional instantiated model into which weights are loaded in place.
        device: Target map location passed to ``torch.load()``.
        strict: Forwarded to ``model.load_state_dict()``.

    Returns:
        Normalized payload dictionary with keys ``state_dict``, ``config``,
        ``metrics``, ``history``, and ``metadata``.
    """
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        payload = dict(ckpt)
        payload.setdefault("config", {})
        payload.setdefault("metrics", {})
        payload.setdefault("history", None)
        payload.setdefault("metadata", {})
    else:
        payload = {
            "state_dict": ckpt,
            "config": {},
            "metrics": {},
            "history": None,
            "metadata": {},
        }

    if model is not None:
        model.load_state_dict(payload["state_dict"], strict=strict)
    return payload


def record_gradients(
    model: nn.Module,
    record: dict,
    epoch: int,
    layers: dict[str, nn.Module] | None = None,
    every: int = 5,
    max_values: int = 10_000,
) -> None:
    """Record subsampled finite gradient snapshots per layer for diagnostic histograms.

    Designed for use inside ``fit(..., callback=...)``; records on epoch 1 and
    every ``every`` epochs thereafter, skipping frozen layers without gradients.

    Args:
        model: Model whose current ``param.grad`` tensors are sampled.
        record: Mutable dictionary populated with ``'epochs'`` and ``'gradients'``.
        epoch: Current 1-based training epoch index.
        layers: Optional mapping from layer/stage display names to ``nn.Module``
            objects (e.g., from ``stage_layers(model)``).
        every: Recording stride in epochs (epoch 1 is always recorded).
        max_values: Maximum gradient scalars retained per layer per snapshot.

    Returns:
        None. Updates ``record`` in place.
    """
    if epoch > 1 and epoch % every != 0:
        return

    if layers is None:
        modules = [m for m in model.modules() if isinstance(m, (nn.Linear, nn.Conv2d))]
        layers = {f"Layer {i} ({type(m).__name__})": m for i, m in enumerate(modules, start=1)}

    record.setdefault("epochs", []).append(int(epoch))
    gradients: dict[str, list[np.ndarray]] = record.setdefault("gradients", {})
    for name, layer in layers.items():
        grads = [p.grad.detach().flatten() for p in layer.parameters() if p.grad is not None]
        if grads:
            values = torch.cat(grads)
            values = values[torch.isfinite(values)]
            if values.numel() > 0:
                stride = max(1, values.numel() // max_values)
                gradients.setdefault(name, []).append(values[::stride].cpu().numpy())


def plot_gradient_histograms(
    tensors: dict[str, list[np.ndarray]],
    epochs: Sequence[int],
    columns: int = 5,
    save_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Plot stacked ridge histograms of layer gradients over recorded epochs.

    Renders smoothed Gaussian-convolved gradient densities per layer from oldest
    epoch (top/back) to newest epoch (bottom/front) in pure matplotlib.

    Args:
        tensors: Mapping from layer/stage name to list of 1D gradient NumPy arrays.
        epochs: Sequence of epoch numbers corresponding to the recorded snapshots.
        columns: Maximum number of subplot panels per row.
        save_path: Optional file path where the rendered PNG is saved.
        show: If True, display via ``plt.show()``; otherwise close the figure.

    Returns:
        None.
    """
    if not tensors:
        print("No recorded gradients to plot.")
        return

    colours = LinearSegmentedColormap.from_list("grad_ridge", ["#fbd6c4", "#7a2a0a"])
    kernel = np.exp(-0.5 * np.linspace(-2, 2, 9) ** 2)
    cols = min(columns, len(tensors))
    rows = -(-len(tensors) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 4.8 * rows), squeeze=False)
    for ax in axes.flat[len(tensors):]:
        ax.axis("off")

    for ax, (name, raw_slices) in zip(axes.flat, tensors.items()):
        slices = [vals[vals != 0] for vals in raw_slices]
        non_empty = [vals for vals in slices if vals.size > 0]
        if not non_empty:
            ax.set(title=f"{name}\n(all zero)")
            ax.axis("off")
            continue

        n = len(slices)
        low, high = np.percentile(np.concatenate(non_empty), [1, 99])
        margin = 0.15 * (high - low) + 1e-8
        bins = np.linspace(low - margin, high + margin, 81)
        centres = (bins[:-1] + bins[1:]) / 2

        counts = np.stack(
            [
                np.convolve(np.histogram(vals, bins)[0], kernel, mode="same")
                if vals.size > 0
                else np.zeros(len(centres))
                for vals in slices
            ]
        )
        heights = 5.0 * counts / max(float(counts.max()), 1.0)

        for k, height in enumerate(heights):
            ax.fill_between(
                centres,
                n - 1 - k,
                n - 1 - k + height,
                facecolor=colours(k / max(1, n - 1)),
                edgecolor="white",
                linewidth=0.6,
                zorder=k,
            )

        ticks = list(range(0, n, max(1, round(n / 5))))
        ax.set_yticks([n - 1 - k for k in ticks], [epochs[k] for k in ticks if k < len(epochs)])
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.set(title=name, xlabel="Gradient", ylabel="Epoch", xlim=(bins[0], bins[-1]))
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        ax.ticklabel_format(axis="x", style="sci", scilimits=(-2, 3))
        ax.grid(False)

    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def compare_experiments(
    models: dict[str, nn.Module],
    histories: dict[str, dict],
    metric: str = "weighted_f1",
) -> pd.DataFrame:
    """Build a side-by-side summary table comparing multiple training experiments.

    Args:
        models: Mapping from experiment label to trained PyTorch model.
        histories: Mapping from experiment label to history dict returned by ``fit()``.
        metric: Monitored validation metric key in ``VALID_METRICS``.

    Returns:
        DataFrame indexed by experiment name with trainable parameter count,
        epochs run, best epoch, runtime in minutes, and peak validation score.

    Raises:
        KeyError: If any history dict lacks ``f'val_{metric}'``.
    """
    val_col = f"Validation {METRIC_LABELS.get(metric, metric)}"
    rows: list[dict] = []
    for name, history in histories.items():
        val_series = history.get(f"val_{metric}")
        if val_series is None:
            raise KeyError(f"Experiment {name!r} history does not contain 'val_{metric}'.")
        trainable = (
            sum(p.numel() for p in models[name].parameters() if p.requires_grad)
            if name in models
            else 0
        )
        rows.append(
            {
                "Experiment": name,
                "Trainable parameters": int(trainable),
                "Epochs": int(len(history["train_loss"])),
                "Best epoch": int(history.get("best_epoch", int(np.argmax(val_series)) + 1)),
                "Minutes": round(float(history.get("seconds", 0.0)) / 60.0, 2),
                val_col: round(float(max(val_series)), 4),
            }
        )
    return pd.DataFrame(rows).set_index("Experiment")


def plot_experiment_comparison(
    histories: dict[str, dict],
    metric: str = "weighted_f1",
    offset_fine_tuning: bool = True,
    title: str | None = None,
    save_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Overlay validation loss and monitored metric curves across experiments.

    When ``offset_fine_tuning=True`` and both transfer-learning and fine-tuning
    entries exist, shifts fine-tuning epochs to begin right after transfer learning.

    Args:
        histories: Mapping from experiment label to history dict returned by ``fit()``.
        metric: Monitored metric key in ``VALID_METRICS``.
        offset_fine_tuning: Whether to plot fine-tuning sequentially after transfer learning.
        title: Optional figure super-title.
        save_path: Optional file path where the rendered PNG is saved.
        show: If True, display via ``plt.show()``; otherwise close the figure.

    Returns:
        None.

    Raises:
        ValueError: If ``histories`` is empty.
    """
    if not histories:
        raise ValueError("histories dictionary must be non-empty.")

    tl_epochs = 0
    if offset_fine_tuning:
        for name, hist in histories.items():
            if "transfer" in name.lower():
                tl_epochs = len(hist["val_loss"])
                break

    fig, axes = plt.subplots(1, 2, figsize=(16, 4.8))
    for idx, (name, hist) in enumerate(histories.items()):
        colour = PALETTE[idx % len(PALETTE)]
        offset = tl_epochs if (offset_fine_tuning and "fine" in name.lower()) else 0
        epochs = np.arange(1, len(hist["val_loss"]) + 1) + offset
        axes[0].plot(epochs, hist["val_loss"], color=colour, linewidth=1.8, label=name)
        axes[1].plot(epochs, hist[f"val_{metric}"], color=colour, linewidth=1.8, label=name)

    axes[0].set(title="Validation Loss", xlabel="Epoch")
    axes[1].set(title=f"Validation {METRIC_LABELS.get(metric, metric)}", xlabel="Epoch")
    axes[0].legend()
    axes[1].legend(loc="lower right")
    if title:
        fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def top_confusion_pairs(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    num_classes: int = 10,
    class_names: Sequence[str] | None = None,
    top_k: int = 10,
) -> pd.DataFrame:
    """Extract the most frequent off-diagonal misclassifications from predictions.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels.
        num_classes: Total number of classes.
        class_names: Optional display names aligned to ``0..num_classes-1``.
        top_k: Maximum number of top confusion pairs to return.

    Returns:
        DataFrame with columns ``['true_class', 'predicted_class', 'count',
        'pct_of_true_class']`` sorted descending by misclassification count.
    """
    labels = list(range(num_classes))
    names = [str(n) for n in class_names] if class_names is not None else [f"Class {c}" for c in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    row_totals = cm.sum(axis=1)
    cm_off = cm.copy()
    np.fill_diagonal(cm_off, 0)

    flat_indices = np.argsort(-cm_off, axis=None)
    records: list[dict] = []
    for flat_idx in flat_indices:
        t, p = divmod(int(flat_idx), num_classes)
        count = int(cm_off[t, p])
        if count == 0 or len(records) >= top_k:
            break
        pct = 100.0 * count / row_totals[t] if row_totals[t] > 0 else 0.0
        records.append(
            {
                "true_class": names[t],
                "predicted_class": names[p],
                "count": count,
                "pct_of_true_class": round(pct, 2),
            }
        )
    return pd.DataFrame(records, columns=["true_class", "predicted_class", "count", "pct_of_true_class"])


# ---------------------------------------------------------------------------
# Evaluation, probability blending, and Kaggle submission validation
# ---------------------------------------------------------------------------


def load_model_from_checkpoint(
    checkpoint_path: Path | str,
    device: torch.device | str = "cpu",
    backbone_override: str | None = None,
    num_classes_override: int | None = None,
    dropout_override: float | None = None,
    pooling_override: str | None = None,
    gem_p_override: float | None = None,
    use_hypercolumn_override: bool | None = None,
    hypercolumn_stages_override: Sequence[int] | None = None,
) -> tuple[nn.Module, dict]:
    """Reconstruct an eval-mode ``StarClassifier`` directly from a saved checkpoint.

    Reads architecture settings (including optional ``pooling``, ``gem_p``,
    ``use_hypercolumn``, and ``hypercolumn_stages``) from ``payload['config']``
    without downloading pretrained weights, loads ``state_dict``, and switches
    the model to ``.eval()``.

    Args:
        checkpoint_path: Path to a ``.pt`` file produced by ``save_checkpoint()``
            (or a raw ``state_dict`` when ``backbone_override`` is supplied).
        device: Target PyTorch device onto which the model is loaded.
        backbone_override: Optional backbone name overriding ``config['backbone']``.
        num_classes_override: Optional class count overriding ``config['num_classes']``.
        dropout_override: Optional dropout rate overriding ``config['dropout']``.
        pooling_override: Optional pooling mode overriding ``config['pooling']``
            (defaults to ``'gap'`` for legacy checkpoints).
        gem_p_override: Optional GeM exponent overriding ``config['gem_p']``.
        use_hypercolumn_override: Optional override for ``config['use_hypercolumn']``
            (defaults to ``False`` for legacy checkpoints).
        hypercolumn_stages_override: Optional stage indices overriding
            ``config['hypercolumn_stages']``.

    Returns:
        Tuple ``(model, payload)`` where ``model`` is in ``.eval()`` mode on
        ``device`` and ``payload`` is the normalized checkpoint dictionary.

    Raises:
        ValueError: If no backbone name is found in the checkpoint config or override.
    """
    from noisy_star_image_classifier.model import StarClassifier

    payload = load_checkpoint(checkpoint_path, model=None, device=device)
    config = payload.get("config") or {}

    backbone = backbone_override or config.get("backbone")
    if not backbone:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not store 'backbone' in config; "
            "pass `backbone_override` explicitly."
        )

    num_classes = int(
        num_classes_override if num_classes_override is not None else config.get("num_classes", 10)
    )
    dropout = float(
        dropout_override if dropout_override is not None else config.get("dropout", 0.1)
    )
    pooling = str(
        pooling_override if pooling_override is not None else (config.get("pooling") or "gap")
    )
    gem_p_raw = gem_p_override if gem_p_override is not None else config.get("gem_p")
    gem_p = float(gem_p_raw) if gem_p_raw is not None else 3.0
    use_hypercolumn = bool(
        use_hypercolumn_override
        if use_hypercolumn_override is not None
        else config.get("use_hypercolumn", False)
    )
    hc_stages = (
        hypercolumn_stages_override
        if hypercolumn_stages_override is not None
        else config.get("hypercolumn_stages")
    )

    model = StarClassifier(
        backbone_name=str(backbone),
        num_classes=num_classes,
        pretrained=False,
        trainable_stages=None,
        dropout_rate=dropout,
        freeze_batch_norm=False,
        pooling=pooling,
        gem_p=gem_p,
        use_hypercolumn=use_hypercolumn,
        hypercolumn_stages=hc_stages,
    )
    model.load_state_dict(payload["state_dict"])
    model = model.to(device).eval()
    return model, payload


def blend_probabilities(
    prob_arrays: Sequence[np.ndarray],
    weights: Sequence[float] | None = None,
    mode: str = "arithmetic",
    eps: float = 1e-12,
) -> np.ndarray:
    """Blend multiple probability matrices via weighted arithmetic or geometric mean.

    When ``mode == 'arithmetic'`` (default), returns the weighted linear average
    ``sum_m w_m * p_m``. When ``mode == 'geometric'``, computes the weighted
    geometric mean (log-opinion pool) in log space with numerical stabilization
    and re-normalizes every row so class probabilities sum to ``1.0``.

    Args:
        prob_arrays: Non-empty sequence of float arrays with identical shape ``(N, C)``.
        weights: Optional sequence of non-negative weights (strictly positive sum)
            aligned with ``prob_arrays``; defaults to uniform weighting.
        mode: Blending strategy in ``VALID_BLEND_MODES`` (``'arithmetic'`` or
            ``'geometric'``).
        eps: Positive lower probability floor used to guard ``log(0)`` under
            ``mode == 'geometric'``.

    Returns:
        Blended float32 probability array of shape ``(N, C)``.

    Raises:
        ValueError: If ``prob_arrays`` is empty, shapes mismatch, values are non-finite
            (or negative under geometric mode), ``mode``/``eps`` are invalid, or
            ``weights`` are invalid.
    """
    if mode not in VALID_BLEND_MODES:
        raise ValueError(
            f"Unknown blend mode {mode!r}. Valid choices: {list(VALID_BLEND_MODES)}."
        )
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f"eps must be finite and > 0.0; got {eps!r}.")
    if not prob_arrays:
        raise ValueError("blend_probabilities() requires at least one probability matrix.")

    arrays = [np.asarray(arr, dtype=np.float64) for arr in prob_arrays]
    ref_shape = arrays[0].shape
    if len(ref_shape) != 2:
        raise ValueError(f"Expected 2D probability arrays (N, C); got shape {ref_shape}.")
    for idx, arr in enumerate(arrays):
        if arr.shape != ref_shape:
            raise ValueError(
                f"Probability array {idx} has shape {arr.shape}; expected {ref_shape}."
            )
        if not np.isfinite(arr).all():
            raise ValueError(f"Probability array {idx} contains NaN or infinite values.")
        if mode == "geometric" and (arr < 0.0).any():
            raise ValueError(f"Probability array {idx} contains negative values invalid for geometric blending.")

    if weights is None:
        norm_weights = np.full(len(arrays), 1.0 / len(arrays), dtype=np.float64)
    else:
        if len(weights) != len(arrays):
            raise ValueError(
                f"Length of weights ({len(weights)}) must match number of arrays ({len(arrays)})."
            )
        w = np.asarray(weights, dtype=np.float64)
        if (w < 0).any() or not np.isfinite(w).all() or float(w.sum()) <= 0.0:
            raise ValueError("Ensemble weights must be finite, non-negative, and sum to > 0.")
        norm_weights = w / w.sum()

    if mode == "arithmetic":
        blended = np.zeros(ref_shape, dtype=np.float64)
        for arr, weight in zip(arrays, norm_weights):
            blended += arr * weight
        return blended.astype(np.float32)

    # Numerically stabilized weighted geometric mean (log-opinion pool)
    log_blend = np.zeros(ref_shape, dtype=np.float64)
    for arr, weight in zip(arrays, norm_weights):
        if weight > 0.0:
            log_blend += weight * np.log(np.clip(arr, eps_val, None))
    log_blend -= log_blend.max(axis=1, keepdims=True)
    unnorm = np.exp(log_blend)
    row_sums = unnorm.sum(axis=1, keepdims=True)
    blended = unnorm / np.clip(row_sums, eps_val, None)
    return blended.astype(np.float32)


def plot_confusion_matrix(
    y_true: np.ndarray | Sequence[int],
    y_pred: np.ndarray | Sequence[int],
    num_classes: int = 10,
    class_names: Sequence[str] | None = None,
    normalize: bool = False,
    title: str = "Confusion Matrix",
    save_path: Path | str | None = None,
    show: bool = True,
) -> np.ndarray:
    """Plot an annotated confusion matrix heatmap and return the raw count matrix.

    Args:
        y_true: Ground-truth integer class labels.
        y_pred: Predicted integer class labels.
        num_classes: Total number of classes.
        class_names: Optional axis tick labels aligned to ``0..num_classes-1``.
        normalize: If True, normalize each row by its true-class support.
        title: Plot title string.
        save_path: Optional file path where the rendered PNG is saved.
        show: If True, call ``plt.show()``; otherwise close the figure quietly.

    Returns:
        Raw integer confusion matrix NumPy array of shape ``(num_classes, num_classes)``.
    """
    labels = list(range(num_classes))
    names = [str(n) for n in class_names] if class_names is not None else [str(c) for c in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        display = cm.astype(np.float64) / np.maximum(row_sums, 1)
        vmax = 1.0
        cbar_label = "Row Proportion"
    else:
        display = cm.astype(np.float64)
        vmax = float(display.max()) if display.size else 1.0
        cbar_label = "Images"

    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(display, cmap="Blues", vmin=0.0, vmax=max(vmax, 1e-8))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=cbar_label)

    ax.set_xticks(range(num_classes), names)
    ax.set_yticks(range(num_classes), names)
    ax.set(title=title, xlabel="Predicted Class", ylabel="True Class")
    ax.grid(False)

    threshold = vmax * 0.55
    for i in range(num_classes):
        for j in range(num_classes):
            val = display[i, j]
            text = f"{val:.2f}" if normalize else str(int(cm[i, j]))
            color = "white" if val >= threshold else "#1a1a1a"
            ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9)

    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return cm


def validate_submission(
    submission_df: pd.DataFrame,
    expected_ids: Sequence[str],
    num_classes: int = 10,
) -> dict:
    """Validate a Kaggle submission DataFrame against all competition format rules.

    Verifies exact header ``['id', 'label']``, exact row count, zero missing
    values, exact 1-to-1 ID alignment in submission order, and integer class
    labels strictly inside ``0..num_classes-1``.

    Args:
        submission_df: Candidate submission DataFrame to validate.
        expected_ids: Exact ordered sequence of competition test image IDs.
        num_classes: Number of valid integer class labels (``0..num_classes-1``).

    Returns:
        Summary dictionary containing ``n_rows``, ``class_counts``,
        ``class_percentages``, and ``missing_classes``.

    Raises:
        ValueError: If any submission integrity or formatting constraint fails.
    """
    expected_cols = ["id", "label"]
    if list(submission_df.columns) != expected_cols:
        raise ValueError(
            f"Submission columns must be exactly {expected_cols}; got {list(submission_df.columns)}."
        )

    expected_list = [str(i) for i in expected_ids]
    if len(submission_df) != len(expected_list):
        raise ValueError(
            f"Submission has {len(submission_df)} rows; expected exactly {len(expected_list)}."
        )

    if submission_df["id"].isna().any() or submission_df["label"].isna().any():
        raise ValueError("Submission contains NaN or missing values in 'id' or 'label'.")

    actual_ids = submission_df["id"].astype(str).tolist()
    if actual_ids != expected_list:
        if len(set(actual_ids)) != len(actual_ids):
            raise ValueError("Submission contains duplicate 'id' entries.")
        raise ValueError("Submission 'id' column does not match expected test IDs in exact order.")

    labels_series = submission_df["label"]
    if pd.api.types.is_bool_dtype(labels_series):
        raise ValueError("Submission 'label' column must contain integers, not booleans.")
    if not pd.api.types.is_integer_dtype(labels_series):
        try:
            numeric = pd.to_numeric(labels_series, errors="raise")
        except Exception as exc:
            raise ValueError("Submission 'label' column contains non-numeric values.") from exc
        if not np.all(np.isfinite(numeric)) or not np.all(numeric == np.floor(numeric)):
            raise ValueError("Submission 'label' column contains non-integer float values.")
        label_vals = numeric.astype(np.int64).to_numpy()
    else:
        label_vals = labels_series.astype(np.int64).to_numpy()

    min_label, max_label = int(label_vals.min()), int(label_vals.max())
    if min_label < 0 or max_label >= num_classes:
        raise ValueError(
            f"Submission labels must be in [0, {num_classes - 1}]; found range [{min_label}, {max_label}]."
        )

    counts = np.bincount(label_vals, minlength=num_classes)
    total = max(len(label_vals), 1)
    return {
        "n_rows": int(len(label_vals)),
        "class_counts": {str(c): int(counts[c]) for c in range(num_classes)},
        "class_percentages": {
            str(c): round(100.0 * float(counts[c]) / total, 2) for c in range(num_classes)
        },
        "missing_classes": [int(c) for c in range(num_classes) if counts[c] == 0],
    }


def export_submission(
    ids: Sequence[str],
    preds_or_probs: np.ndarray | Sequence[int],
    output_path: Path | str,
    expected_ids: Sequence[str] | None = None,
    num_classes: int = 10,
) -> tuple[Path, dict]:
    """Export predictions to a validated Kaggle ``id,label`` CSV file.

    Accepts either 1D integer predictions or 2D class probability matrices,
    validates all competition formatting rules before and after writing to disk,
    and returns the saved path with predicted class distribution statistics.

    Args:
        ids: Ordered sequence of test image IDs aligned with ``preds_or_probs``.
        preds_or_probs: 1D integer class predictions ``(N,)`` or 2D class
            probabilities ``(N, C)`` (converted via ``argmax(axis=1)``).
        output_path: Destination ``.csv`` file path.
        expected_ids: Optional authoritative submission ID sequence to verify exact
            order against; defaults to ``ids``.
        num_classes: Number of valid integer class labels.

    Returns:
        Tuple ``(saved_path, validation_summary)``.

    Raises:
        ValueError: If input lengths mismatch or submission validation fails.
    """
    arr = np.asarray(preds_or_probs)
    if arr.ndim == 2:
        if arr.shape[1] != num_classes:
            raise ValueError(
                f"Expected probability matrix with {num_classes} columns; got {arr.shape[1]}."
            )
        preds = arr.argmax(axis=1).astype(np.int64)
    elif arr.ndim == 1:
        preds = arr
    else:
        raise ValueError(f"Expected 1D predictions or 2D probabilities; got {arr.ndim}D array.")

    id_list = [str(i) for i in ids]
    if len(id_list) != len(preds):
        raise ValueError(
            f"Length of ids ({len(id_list)}) does not match predictions ({len(preds)})."
        )

    sub_df = pd.DataFrame({"id": id_list, "label": preds})
    ref_ids = expected_ids if expected_ids is not None else id_list
    validate_submission(sub_df, expected_ids=ref_ids, num_classes=num_classes)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sub_df["label"] = sub_df["label"].astype(np.int64)
    sub_df.to_csv(out_path, index=False, lineterminator="\n")

    # Re-read from disk to guarantee exact serialization integrity
    reloaded = pd.read_csv(out_path, dtype={"id": str})
    summary = validate_submission(reloaded, expected_ids=ref_ids, num_classes=num_classes)
    return out_path, summary


# ---------------------------------------------------------------------------
# OOF error analysis and quality-stratified diagnostics
# ---------------------------------------------------------------------------


def _annotate_oof_with_quality(
    oof_df: pd.DataFrame,
    metadata_dir: Path | str,
) -> pd.DataFrame:
    """Enrich an OOF predictions DataFrame with photometric stats and leak-free quality flags.

    Compares each validation sample's ``noise_est`` and ``brightness`` against its
    own fold's training-derived cutoffs from ``cleaning_thresholds.csv`` and flags
    whether its ``group_id`` belongs to a label-conflicting near-duplicate group.

    Args:
        oof_df: OOF predictions table containing at least ``'id'`` and ``'label'``.
        metadata_dir: Directory containing ``folds.csv``, ``image_stats.csv``, and
            ``cleaning_thresholds.csv``.

    Returns:
        Copy of ``oof_df`` enriched with ``group_id``, ``brightness``, ``noise_est``,
        ``contrast``, ``color_spread``, ``is_high_noise``, ``is_high_brightness``,
        ``is_label_conflict``, and ``is_any_flagged``.
    """
    meta_dir = Path(metadata_dir)
    enriched = oof_df.copy()
    enriched["id"] = enriched["id"].astype(str)

    folds_df = pd.read_csv(meta_dir / "folds.csv", dtype={"id": str, "group_id": str})
    stats_df = pd.read_csv(meta_dir / "image_stats.csv", dtype={"id": str})
    thr_df = pd.read_csv(meta_dir / "cleaning_thresholds.csv")

    # Identify duplicate groups whose images carry conflicting labels in folds.csv
    labels_per_group = folds_df.groupby("group_id")["label"].nunique()
    conflict_groups = set(labels_per_group[labels_per_group > 1].index)

    join_fold_cols = ["id", "group_id"] + ([] if "fold" in enriched.columns else ["fold"])
    enriched = enriched.merge(folds_df[join_fold_cols], on="id", how="left", validate="one_to_one")

    stat_cols = [c for c in ("brightness", "noise_est", "contrast", "color_spread") if c in stats_df.columns]
    enriched = enriched.merge(stats_df[["id", *stat_cols]], on="id", how="left", validate="one_to_one")
    enriched = enriched.merge(
        thr_df[["fold", "noise_threshold", "brightness_threshold"]],
        on="fold",
        how="left",
    )

    enriched["is_high_noise"] = (
        enriched["noise_est"] > enriched["noise_threshold"]
        if "noise_est" in enriched.columns
        else False
    )
    enriched["is_high_brightness"] = (
        enriched["brightness"] > enriched["brightness_threshold"]
        if "brightness" in enriched.columns
        else False
    )
    enriched["is_label_conflict"] = enriched["group_id"].isin(conflict_groups)
    enriched["is_any_flagged"] = (
        enriched["is_high_noise"] | enriched["is_high_brightness"] | enriched["is_label_conflict"]
    )
    return enriched.drop(columns=["noise_threshold", "brightness_threshold"])


def summarize_errors_by_quality(
    oof_df: pd.DataFrame,
    metadata_dir: Path | str,
) -> pd.DataFrame:
    """Compare OOF accuracy, error rate, and Weighted F1 across image-quality slices.

    Slices validation predictions into ``all``, ``clean`` (unflagged),
    ``any_flagged``, ``high_noise``, ``high_brightness``, and ``label_conflict``
    subsets using fold-aligned training thresholds to quantify how each artifact
    affects model performance.

    Args:
        oof_df: OOF predictions table containing ``'id'``, ``'label'``, and ``'pred'``.
        metadata_dir: Directory containing ``folds.csv``, ``image_stats.csv``, and
            ``cleaning_thresholds.csv``.

    Returns:
        DataFrame indexed by slice name with ``n_images``, ``pct_of_oof``,
        ``n_errors``, ``error_rate_pct``, ``accuracy``, ``f1_macro``, and
        ``f1_weighted``.
    """
    enriched = _annotate_oof_with_quality(oof_df, metadata_dir=metadata_dir)
    n_total = max(len(enriched), 1)

    slices: list[tuple[str, pd.Series]] = [
        ("all", pd.Series(True, index=enriched.index)),
        ("clean (unflagged)", ~enriched["is_any_flagged"]),
        ("any_flagged", enriched["is_any_flagged"]),
        ("high_noise", enriched["is_high_noise"]),
        ("high_brightness", enriched["is_high_brightness"]),
        ("label_conflict", enriched["is_label_conflict"]),
    ]

    rows: list[dict] = []
    for name, mask in slices:
        sub = enriched[mask]
        n = len(sub)
        if n == 0:
            rows.append(
                {
                    "slice": name,
                    "n_images": 0,
                    "pct_of_oof": 0.0,
                    "n_errors": 0,
                    "error_rate_pct": np.nan,
                    "accuracy": np.nan,
                    "f1_macro": np.nan,
                    "f1_weighted": np.nan,
                }
            )
            continue
        y_t = sub["label"].astype(int).to_numpy()
        y_p = sub["pred"].astype(int).to_numpy()
        n_err = int((y_t != y_p).sum())
        metrics = compute_classification_metrics(y_t, y_p)
        rows.append(
            {
                "slice": name,
                "n_images": int(n),
                "pct_of_oof": round(100.0 * n / n_total, 2),
                "n_errors": n_err,
                "error_rate_pct": round(100.0 * n_err / n, 2),
                "accuracy": round(metrics["accuracy"], 4),
                "f1_macro": round(metrics["f1_macro"], 4),
                "f1_weighted": round(metrics["f1_weighted"], 4),
            }
        )
    return pd.DataFrame(rows).set_index("slice")


def find_most_confident_mistakes(
    oof_df: pd.DataFrame,
    num_classes: int = 10,
    top_k: int = 16,
    metadata_dir: Path | str | None = None,
) -> pd.DataFrame:
    """Rank misclassified OOF predictions by highest predicted-class confidence.

    Helps uncover mislabeled examples, label-conflicting near-duplicates, and
    systematic visual confusions by surfacing high-confidence model disagreements.

    Args:
        oof_df: OOF predictions table containing ``'id'``, ``'label'``, ``'pred'``,
            and probability columns ``'prob_0' .. f'prob_{num_classes - 1}'``.
        num_classes: Number of target classes.
        top_k: Maximum number of top confident mistakes to return.
        metadata_dir: Optional metadata directory used to attach photometric stats
            and quality flags (``is_high_noise``, ``is_high_brightness``,
            ``is_label_conflict``).

    Returns:
        DataFrame of up to ``top_k`` misclassified rows sorted descending by
        ``pred_confidence``, including ``true_confidence`` and ``confidence_margin``.

    Raises:
        ValueError: If required columns are missing from ``oof_df``.
    """
    prob_cols = [f"prob_{c}" for c in range(num_classes)]
    required = {"id", "label", "pred", *prob_cols}
    missing = required - set(oof_df.columns)
    if missing:
        raise ValueError(f"oof_df is missing required column(s): {sorted(missing)}.")

    work = oof_df.copy()
    work["id"] = work["id"].astype(str)
    probs = work[prob_cols].to_numpy(dtype=np.float32)
    labels = work["label"].astype(int).to_numpy()
    preds = work["pred"].astype(int).to_numpy()
    row_idx = np.arange(len(work))

    work["pred_confidence"] = probs[row_idx, preds]
    work["true_confidence"] = probs[row_idx, labels]
    work["confidence_margin"] = work["pred_confidence"] - work["true_confidence"]

    mistakes = work[preds != labels].copy()
    if metadata_dir is not None and len(mistakes) > 0:
        mistakes = _annotate_oof_with_quality(mistakes, metadata_dir=metadata_dir)

    mistakes = (
        mistakes.sort_values(
            ["pred_confidence", "confidence_margin"],
            ascending=[False, False],
            kind="mergesort",
        )
        .head(top_k)
        .reset_index(drop=True)
    )
    return mistakes


def plot_most_confident_mistakes(
    data_dir: Path | str,
    mistakes_df: pd.DataFrame,
    split: str = "train",
    cols: int = 4,
    figsize_per_tile: float = 3.0,
    suptitle: str = "Most Confident Mistakes (OOF Validation)",
    save_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Render a grid of top high-confidence misclassifications with quality tags.

    Args:
        data_dir: Root directory containing the split PNG subfolder.
        mistakes_df: DataFrame returned by ``find_most_confident_mistakes()``.
        split: Split subfolder name (``'train'`` for OOF validation images).
        cols: Number of image columns per row.
        figsize_per_tile: Side length in inches allocated to each tile.
        suptitle: Figure title displayed above the grid.
        save_path: Optional PNG destination path.
        show: If True, display via ``plt.show()``; otherwise close the figure.

    Returns:
        None.
    """
    n = len(mistakes_df)
    if n == 0:
        print("No misclassified samples to display.")
        return

    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(figsize_per_tile * cols, (figsize_per_tile + 0.45) * rows),
        squeeze=False,
    )
    for ax in axes.flat[n:]:
        ax.axis("off")

    root = Path(data_dir)
    for ax, rec in zip(axes.flat, mistakes_df.itertuples(index=False)):
        ax.imshow(load_rgb(root, split, str(rec.id)))
        tags: list[str] = []
        if getattr(rec, "is_label_conflict", False):
            tags.append("conflict")
        if getattr(rec, "is_high_noise", False):
            tags.append("noise")
        if getattr(rec, "is_high_brightness", False):
            tags.append("bright")
        tag_str = f" [{', '.join(tags)}]" if tags else ""
        ax.set_title(
            f"{rec.id}{tag_str}\nTrue {rec.label} ({rec.true_confidence:.2f}) -> "
            f"Pred {rec.pred} ({rec.pred_confidence:.2f})",
            fontsize=8.5,
            color=PALETTE[7],
        )
        ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=1.01)
    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Grad-CAM explainability and spatial attention visualization
# ---------------------------------------------------------------------------


def scale_maps(
    maps: torch.Tensor,
    size: tuple[int, int],
) -> torch.Tensor:
    """Upsample spatial activation maps and normalize positive activations to ``[0, 1]``.

    Args:
        maps: 4D tensor of shape ``(B, 1, h, w)`` containing raw spatial heatmaps.
        size: Target ``(H, W)`` output spatial resolution.

    Returns:
        Detached CPU float32 tensor of shape ``(B, H, W)`` scaled per image into ``[0, 1]``.
    """
    upsampled = F.interpolate(maps.float(), size=size, mode="bilinear", align_corners=False)
    positive = F.relu(upsampled)[:, 0]
    denom = positive.amax(dim=(1, 2), keepdim=True) + 1e-8
    return (positive / denom).detach().cpu()


def default_gradcam_layers(model: nn.Module) -> dict[str, nn.Module]:
    """Select an informative progression of intermediate-to-final spatial layers for Grad-CAM.

    Chooses architecture-appropriate semantic stages for ``densenet161``,
    ``efficientnet_v2_m``, and ``convnext_base`` (or evenly spaced stages for any
    other model exposing ``model.backbone.features``).

    Args:
        model: ``StarClassifier`` (or compatible module with ``backbone.features``).

    Returns:
        Ordered dictionary mapping human-readable stage labels to ``nn.Module`` layers,
        ending with the final spatial feature stage.

    Raises:
        ValueError: If ``model`` does not expose ``backbone.features``.
    """
    backbone = getattr(model, "backbone", None)
    features = getattr(backbone, "features", None) if backbone is not None else None
    if features is None:
        raise ValueError("default_gradcam_layers() expects a model exposing `model.backbone.features`.")

    name = getattr(model, "backbone_name", "")
    named_stages = list(features.named_children())

    if name == "densenet161":
        indices = [4, 6, 8, 10, 11]
    elif name == "efficientnet_v2_m":
        indices = [3, 4, 5, 6, 7, 8]
    elif name == "convnext_base":
        indices = [1, 3, 5, 7]
    else:
        n_stages = len(named_stages)
        indices = sorted(
            {int(round(i)) for i in np.linspace(max(0, n_stages // 3), n_stages - 1, min(5, n_stages))}
        )

    selected: dict[str, nn.Module] = {}
    for idx in indices:
        if 0 <= idx < len(named_stages):
            child_name, mod = named_stages[idx]
            label = f"Stage {idx}" if child_name.isdigit() else f"Stage {idx} ({child_name})"
            selected[label] = mod
    return selected


def grad_cam(
    model: nn.Module,
    x: torch.Tensor,
    layer: nn.Module,
    classes: int | Sequence[int] | torch.Tensor,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Compute positive Grad-CAM heatmaps for ``layer`` across a batch of images.

    Safely clones hooked activations and registers a tensor gradient hook so
    backbones containing in-place activations (such as DenseNet's ``F.relu(...,
    inplace=True)``) and frozen transfer-learning stages compute exact gradients
    without side effects.

    Args:
        model: Trained classification model evaluated in ``.eval()`` mode.
        x: Normalized input image batch of shape ``(B, 3, H, W)``.
        layer: Target convolutional/feature ``nn.Module`` whose spatial output is hooked.
        classes: Single target class index (broadcast across batch) or length-``B``
            sequence/tensor of target class indices.
        device: Optional target device; defaults to the device of ``model``'s parameters.

    Returns:
        CPU float32 heatmap tensor of shape ``(B, H, W)`` normalized per image to ``[0, 1]``.

    Raises:
        RuntimeError: If the hooked layer did not produce a 4D spatial activation tensor
            or did not receive gradients during backpropagation.
    """
    target_device = device if device is not None else next(model.parameters()).device
    model.eval()

    stored: dict[str, torch.Tensor] = {}

    def _forward_hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
        """Capture cloned spatial activations and register a backward gradient hook.

        Args:
            _module: Hooked PyTorch layer (unused).
            _inputs: Input tensors to the hooked layer (unused).
            output: Forward activation tensor emitted by ``layer``.

        Returns:
            None.
        """
        stored["activations"] = output.detach().clone()

        def _grad_hook(grad: torch.Tensor) -> None:
            """Store a detached clone of the gradient flowing into ``output``.

            Args:
                grad: Backpropagated gradient tensor matching ``output``.

            Returns:
                None.
            """
            stored["gradients"] = grad.detach().clone()

        output.register_hook(_grad_hook)

    handle = layer.register_forward_hook(_forward_hook)
    try:
        with torch.enable_grad():
            x_in = x.detach().to(target_device).requires_grad_(True)
            logits = model(x_in)

            if isinstance(classes, int):
                class_idx = torch.full((x_in.size(0),), classes, dtype=torch.long, device=target_device)
            else:
                class_idx = torch.as_tensor(classes, dtype=torch.long, device=target_device)
                if class_idx.ndim == 0:
                    class_idx = class_idx.expand(x_in.size(0))

            batch_idx = torch.arange(x_in.size(0), device=target_device)
            target_logits = logits[batch_idx, class_idx].sum()
            model.zero_grad(set_to_none=True)
            target_logits.backward()
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)

    if "activations" not in stored or "gradients" not in stored:
        raise RuntimeError("Grad-CAM failed to capture activations or gradients on the target layer.")

    activations = stored["activations"].float()
    gradients = stored["gradients"].float()
    if activations.ndim != 4:
        raise RuntimeError(
            f"Grad-CAM requires a 4D (B, C, h, w) feature map; got shape {tuple(activations.shape)}."
        )

    alphas = gradients.mean(dim=(2, 3), keepdim=True)
    raw_cam = (alphas * activations).sum(dim=1, keepdim=True)
    return scale_maps(raw_cam, size=(x.shape[-2], x.shape[-1]))


def show_cam_overlays(
    raw_images: Sequence[np.ndarray],
    map_rows: Sequence[torch.Tensor | np.ndarray],
    row_titles: Sequence[str],
    column_titles: Sequence[str] | None = None,
    cmap: str = "inferno",
    alpha: float = 0.58,
    suptitle: str | None = None,
    save_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Plot original RGB images in row 0 followed by heatmap overlays for each map row.

    Args:
        raw_images: Sequence of ``N`` uint8 or float ``(H, W, 3)`` RGB images.
        map_rows: Sequence of ``R`` heatmap batches, each of shape ``(N, H, W)`` in ``[0, 1]``.
        row_titles: Sequence of ``R`` y-axis row titles matching ``map_rows``.
        column_titles: Optional sequence of ``N`` column header titles.
        cmap: Matplotlib colormap name used for the heatmap overlay.
        alpha: Overlay opacity in ``[0, 1]``.
        suptitle: Optional figure super-title.
        save_path: Optional file path where the rendered PNG is saved.
        show: If True, display via ``plt.show()``; otherwise close the figure quietly.

    Returns:
        None.

    Raises:
        ValueError: If ``raw_images`` or ``map_rows`` is empty or counts mismatch.
    """
    n_cols = len(raw_images)
    n_map_rows = len(map_rows)
    if n_cols == 0 or n_map_rows == 0:
        raise ValueError("show_cam_overlays() requires non-empty `raw_images` and `map_rows`.")
    if len(row_titles) != n_map_rows:
        raise ValueError(
            f"Length of row_titles ({len(row_titles)}) must match map_rows ({n_map_rows})."
        )

    fig, axes = plt.subplots(
        n_map_rows + 1,
        n_cols,
        figsize=(3.2 * n_cols + 1.0, 3.2 * (n_map_rows + 1)),
        squeeze=False,
    )
    im_handle = None
    for j, img in enumerate(raw_images):
        axes[0, j].imshow(img)
        if column_titles is not None:
            axes[0, j].set_title(column_titles[j], fontsize=9.5)
        for r, maps in enumerate(map_rows, start=1):
            m_arr = maps.detach().cpu().numpy() if isinstance(maps, torch.Tensor) else np.asarray(maps)
            axes[r, j].imshow(img)
            im_handle = axes[r, j].imshow(m_arr[j], cmap=cmap, alpha=alpha, vmin=0.0, vmax=1.0)

    for r, title in enumerate(["Image", *row_titles]):
        axes[r, 0].set_ylabel(title, fontsize=10.5)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    if im_handle is not None:
        fig.colorbar(im_handle, ax=axes.ravel().tolist(), shrink=0.65, label="Grad-CAM intensity (scaled)")
    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=1.01)
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_attention_masks(
    raw_images: Sequence[np.ndarray],
    heatmaps: torch.Tensor | np.ndarray,
    titles: Sequence[str] | None = None,
    title_colors: Sequence[str] | None = None,
    threshold: float = 0.5,
    cols: int = 4,
    suptitle: str | None = None,
    save_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Overlay thresholded Grad-CAM attention masks and contours onto RGB star images.

    Highlights spatial regions where the normalized heatmap meets or exceeds
    ``threshold`` so border shortcuts or background-noise focus are immediately visible.

    Args:
        raw_images: Sequence of ``N`` uint8 or float ``(H, W, 3)`` RGB images.
        heatmaps: Batch of normalized ``[0, 1]`` heatmaps of shape ``(N, H, W)``.
        titles: Optional per-tile titles aligned with ``raw_images``.
        title_colors: Optional per-tile title text colors (e.g., red for errors).
        threshold: Cutoff in ``(0.0, 1.0)`` defining the high-attention binary mask.
        cols: Maximum number of columns per row.
        suptitle: Optional figure super-title.
        save_path: Optional file path where the rendered PNG is saved.
        show: If True, display via ``plt.show()``; otherwise close the figure quietly.

    Returns:
        None.

    Raises:
        ValueError: If ``raw_images`` is empty, ``threshold`` is outside ``(0, 1)``,
            or heatmap batch size mismatches ``len(raw_images)``.
    """
    n = len(raw_images)
    if n == 0:
        raise ValueError("plot_attention_masks() requires at least one image.")
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must lie strictly in (0.0, 1.0); got {threshold}.")

    h_arr = heatmaps.detach().cpu().numpy() if isinstance(heatmaps, torch.Tensor) else np.asarray(heatmaps)
    if h_arr.ndim != 3 or h_arr.shape[0] != n:
        raise ValueError(
            f"Expected heatmaps of shape ({n}, H, W); got {tuple(h_arr.shape)}."
        )

    n_cols = min(cols, n)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(3.6 * n_cols, 3.8 * n_rows),
        squeeze=False,
    )
    for ax in axes.flat[n:]:
        ax.axis("off")

    for i, (ax, img) in enumerate(zip(axes.flat, raw_images)):
        mask = h_arr[i] >= threshold
        ax.imshow(img)
        if mask.any():
            masked_overlay = np.ma.masked_where(~mask, mask.astype(np.float32))
            ax.imshow(masked_overlay, cmap="autumn", alpha=0.45, vmin=0.0, vmax=1.0)
        if mask.any() and not mask.all():
            ax.contour(mask.astype(np.float32), levels=[0.5], colors=PALETTE[2], linewidths=2.0)
        if titles is not None:
            color = title_colors[i] if title_colors is not None else "black"
            ax.set_title(titles[i], fontsize=9.5, color=color)
        ax.axis("off")

    if suptitle:
        fig.suptitle(suptitle, fontsize=13, y=1.01)
    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


# ---------------------------------------------------------------------------
# Semi-supervised pseudo-labeling generation and diagnostics
# ---------------------------------------------------------------------------


def load_test_probabilities(path: Path | str) -> dict:
    """Load and validate a cached test probability archive produced by ``evaluate.py``.

    Reads ``ids`` and ``probs`` arrays (plus optional checkpoint metadata) from a
    ``.npz`` file generated with ``--save-probs``, ensuring finite probabilities
    and unique string image identifiers aligned row-for-row.

    Args:
        path: Path to a ``test_probabilities.npz`` archive.

    Returns:
        Dictionary containing ``'ids'`` (``list[str]``), ``'probs'``
        (``float32`` array of shape ``(N, C)``), ``'checkpoints'`` (``list[str]``),
        ``'weights'`` (``list[float]``), ``'tta_mode'`` (``str | None``), and
        ``'path'`` (resolved string path).

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If required arrays are missing, malformed, contain non-finite
            values, or contain duplicate IDs.
    """
    npz_path = Path(path)
    if not npz_path.is_file():
        raise FileNotFoundError(f"Test probability archive not found: {npz_path}")

    with np.load(npz_path, allow_pickle=False) as data:
        if "ids" not in data or "probs" not in data:
            raise ValueError(
                f"Archive {npz_path} must contain 'ids' and 'probs' arrays; "
                f"found keys {sorted(data.files)}."
            )
        ids = [str(item) for item in data["ids"].tolist()]
        probs = np.asarray(data["probs"], dtype=np.float32)
        checkpoints = [str(item) for item in data["checkpoints"].tolist()] if "checkpoints" in data else []
        weights = [float(item) for item in data["weights"].tolist()] if "weights" in data else []
        tta_mode = str(data["tta_mode"].item()) if "tta_mode" in data else None
        blend_mode = str(data["blend_mode"].item()) if "blend_mode" in data else None
        temperatures = (
            [float(item) for item in data["temperatures"].tolist()]
            if "temperatures" in data
            else None
        )

    if probs.ndim != 2 or probs.shape[0] == 0 or probs.shape[1] < 2:
        raise ValueError(
            f"Expected 2D probability matrix (N >= 1, C >= 2) in {npz_path}; got {probs.shape}."
        )
    if len(ids) != probs.shape[0]:
        raise ValueError(
            f"ID count ({len(ids)}) does not match probability rows ({probs.shape[0]}) in {npz_path}."
        )
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate image IDs found in {npz_path}.")
    if not np.isfinite(probs).all():
        raise ValueError(f"Non-finite values found in probability matrix of {npz_path}.")

    return {
        "ids": ids,
        "probs": probs,
        "checkpoints": checkpoints,
        "weights": weights,
        "tta_mode": tta_mode,
        "blend_mode": blend_mode,
        "temperatures": temperatures,
        "path": str(npz_path),
    }


def align_teacher_archives(
    archives: Sequence[dict],
) -> tuple[list[str], list[np.ndarray]]:
    """Verify and align multiple teacher probability archives onto a shared ID order.

    Ensures all teacher archives cover the exact same set of test image IDs and
    number of classes, reordering rows when needed so every probability matrix
    aligns 1-to-1 with the first archive's ID order.

    Args:
        archives: Non-empty sequence of dictionaries returned by ``load_test_probabilities()``.

    Returns:
        Tuple ``(reference_ids, aligned_probs_list)`` where every probability array
        shares identical row ordering matching ``reference_ids`` and identical column count.

    Raises:
        ValueError: If ``archives`` is empty, ID sets differ across teachers, or
            class dimensions mismatch.
    """
    if not archives:
        raise ValueError("At least one teacher probability archive is required.")

    ref_ids = list(archives[0]["ids"])
    ref_set = set(ref_ids)
    ref_classes = archives[0]["probs"].shape[1]
    aligned_probs: list[np.ndarray] = [archives[0]["probs"]]

    for archive in archives[1:]:
        probs = archive["probs"]
        if probs.shape[1] != ref_classes:
            raise ValueError(
                f"Class count mismatch in {archive['path']}: got {probs.shape[1]}, expected {ref_classes}."
            )
        cur_ids = archive["ids"]
        if cur_ids == ref_ids:
            aligned_probs.append(probs)
        elif set(cur_ids) == ref_set:
            idx_map = {img_id: idx for idx, img_id in enumerate(cur_ids)}
            order = [idx_map[img_id] for img_id in ref_ids]
            aligned_probs.append(probs[order])
        else:
            raise ValueError(
                f"Test ID set mismatch between {archives[0]['path']} and {archive['path']}."
            )

    return ref_ids, aligned_probs


def build_pseudo_labels(
    probs_list: Sequence[np.ndarray],
    ids: Sequence[str],
    weights: Sequence[float] | None = None,
    min_confidence: float = 0.95,
    min_margin: float = 0.0,
    require_agreement: bool = False,
    max_per_class: int | None = None,
    split: str = "test",
    expected_ids: Sequence[str] | None = None,
    blend_mode: str = "arithmetic",
) -> tuple[pd.DataFrame, dict]:
    """Filter blended teacher test probabilities into high-confidence pseudo-labels.

    Blends one or more teacher probability matrices via ``blend_probabilities()``
    (supporting ``'arithmetic'`` and ``'geometric'`` weighting) and retains samples
    whose top-1 probability meets ``min_confidence``, whose top-1 minus top-2 gap
    meets ``min_margin``, and (optionally) whose individual teachers all agree on
    the predicted class. Optionally caps accepted samples per class by descending
    confidence to preserve class balance.

    Args:
        probs_list: Non-empty sequence of aligned ``(N, C)`` teacher probability matrices.
        ids: Ordered sequence of ``N`` unique unlabeled sample IDs aligned with ``probs_list``.
        weights: Optional non-negative teacher blending weights aligned with ``probs_list``.
        min_confidence: Minimum blended top-1 probability in ``(0.0, 1.0]``.
        min_margin: Minimum top-1 minus top-2 probability margin in ``[0.0, 1.0]``.
        require_agreement: If True and multiple teachers are supplied, require every
            teacher's argmax prediction to match the blended prediction.
        max_per_class: Optional positive cap on retained pseudo-labels per class
            (keeps the highest-confidence samples within each class).
        split: Subdirectory name under ``data_dir`` used to construct ``relative_path``.
        expected_ids: Optional set/sequence of valid competition test IDs; raises
            ``ValueError`` if any ID in ``ids`` is not a valid member.
        blend_mode: Probability blending mode in ``VALID_BLEND_MODES`` (default
            ``'arithmetic'``).

    Returns:
        Tuple ``(pseudo_df, summary)`` where ``pseudo_df`` has columns
        ``['id', 'label', 'confidence', 'margin', 'teacher_agreement', 'relative_path', 'is_pseudo']``
        sorted deterministically by ``'id'``, and ``summary`` reports acceptance
        rates, confidence sweep counts, and per-class breakdowns.

    Raises:
        ValueError: If thresholds, caps, IDs, blend mode, or probability matrices are invalid.
    """
    if not 0.0 < min_confidence <= 1.0:
        raise ValueError(f"min_confidence must lie in (0.0, 1.0]; got {min_confidence}.")
    if not 0.0 <= min_margin <= 1.0:
        raise ValueError(f"min_margin must lie in [0.0, 1.0]; got {min_margin}.")
    if max_per_class is not None and max_per_class < 1:
        raise ValueError(f"max_per_class must be >= 1 or None; got {max_per_class}.")

    id_list = [str(item) for item in ids]
    if len(set(id_list)) != len(id_list):
        raise ValueError("Candidate IDs passed to build_pseudo_labels() must be unique.")
    if expected_ids is not None:
        valid_set = {str(item) for item in expected_ids}
        unknown_ids = set(id_list) - valid_set
        if unknown_ids:
            sample_bad = sorted(unknown_ids)[:5]
            raise ValueError(
                f"Found {len(unknown_ids)} unexpected ID(s) outside expected_ids (e.g. {sample_bad})."
            )

    blended = blend_probabilities(probs_list, weights=weights, mode=blend_mode)
    n_samples, num_classes = blended.shape
    if len(id_list) != n_samples:
        raise ValueError(
            f"Length of ids ({len(id_list)}) does not match probability rows ({n_samples})."
        )

    preds = blended.argmax(axis=1).astype(np.int64)
    part = np.partition(blended, kth=num_classes - 2, axis=1)
    top1 = part[:, -1].astype(np.float32)
    top2 = part[:, -2].astype(np.float32)
    margins = (top1 - top2).astype(np.float32)

    n_teachers = len(probs_list)
    if n_teachers > 1:
        teacher_preds = np.stack(
            [np.asarray(arr, dtype=np.float32).argmax(axis=1) for arr in probs_list],
            axis=0,
        )
        agreement_frac = (teacher_preds == preds[None, :]).mean(axis=0).astype(np.float32)
        all_agree = np.all(teacher_preds == preds[None, :], axis=0)
    else:
        agreement_frac = np.ones(n_samples, dtype=np.float32)
        all_agree = np.ones(n_samples, dtype=bool)

    mask = (top1 >= min_confidence) & (margins >= min_margin)
    if require_agreement and n_teachers > 1:
        mask &= all_agree

    accepted_idx = np.flatnonzero(mask)
    pseudo_df = pd.DataFrame(
        {
            "id": [id_list[i] for i in accepted_idx],
            "label": preds[accepted_idx].astype(np.int64),
            "confidence": top1[accepted_idx].astype(np.float32),
            "margin": margins[accepted_idx].astype(np.float32),
            "teacher_agreement": agreement_frac[accepted_idx].astype(np.float32),
            "relative_path": [f"{split}/{id_list[i]}.png" for i in accepted_idx],
            "is_pseudo": np.ones(len(accepted_idx), dtype=bool),
        }
    )

    if max_per_class is not None and not pseudo_df.empty:
        capped_parts: list[pd.DataFrame] = []
        for cls_id in range(num_classes):
            cls_df = pseudo_df[pseudo_df["label"] == cls_id]
            if not cls_df.empty:
                cls_df = cls_df.sort_values(
                    by=["confidence", "margin", "id"],
                    ascending=[False, False, True],
                ).head(max_per_class)
                capped_parts.append(cls_df)
        pseudo_df = (
            pd.concat(capped_parts, ignore_index=True)
            if capped_parts
            else pseudo_df.iloc[:0].copy()
        )

    pseudo_df = pseudo_df.sort_values("id", ascending=True).reset_index(drop=True)

    counts = (
        np.bincount(pseudo_df["label"].to_numpy(dtype=np.int64), minlength=num_classes)
        if not pseudo_df.empty
        else np.zeros(num_classes, dtype=np.int64)
    )
    n_accepted = int(len(pseudo_df))
    denom = max(n_accepted, 1)
    sweep_thresholds = (0.80, 0.85, 0.90, 0.95, 0.97, 0.99)
    confidence_sweep = {
        f"{thr:.2f}": int((top1 >= thr).sum()) for thr in sweep_thresholds
    }

    summary = {
        "n_candidates": int(n_samples),
        "n_accepted": n_accepted,
        "acceptance_rate_pct": round(100.0 * n_accepted / max(n_samples, 1), 2),
        "n_teachers": int(n_teachers),
        "blend_mode": blend_mode,
        "num_classes": int(num_classes),
        "min_confidence": float(min_confidence),
        "min_margin": float(min_margin),
        "require_agreement": bool(require_agreement),
        "max_per_class": int(max_per_class) if max_per_class is not None else None,
        "teacher_full_agreement_pct": round(100.0 * float(all_agree.mean()), 2),
        "mean_confidence_accepted": round(float(pseudo_df["confidence"].mean()), 4) if n_accepted else None,
        "min_confidence_accepted": round(float(pseudo_df["confidence"].min()), 4) if n_accepted else None,
        "mean_margin_accepted": round(float(pseudo_df["margin"].mean()), 4) if n_accepted else None,
        "confidence_sweep_counts": confidence_sweep,
        "accepted_class_counts": {str(c): int(counts[c]) for c in range(num_classes)},
        "accepted_class_percentages": {
            str(c): round(100.0 * float(counts[c]) / denom, 2) if n_accepted else 0.0
            for c in range(num_classes)
        },
        "missing_classes": [int(c) for c in range(num_classes) if counts[c] == 0],
    }
    return pseudo_df, summary


def plot_pseudo_label_summary(
    all_confidences: np.ndarray | Sequence[float],
    pseudo_df: pd.DataFrame,
    min_confidence: float,
    num_classes: int = 10,
    gold_class_counts: Sequence[int] | None = None,
    title: str | None = None,
    save_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Plot teacher confidence distribution and per-class accepted pseudo-label counts.

    Renders a two-panel diagnostic figure comparing the test-set top-1 confidence
    histogram against the ``min_confidence`` threshold alongside per-class accepted
    pseudo-label counts (optionally juxtaposed with gold training counts).

    Args:
        all_confidences: 1D sequence/array of blended top-1 teacher probabilities
            across all candidate test images.
        pseudo_df: Accepted pseudo-label DataFrame containing a ``'label'`` column.
        min_confidence: Confidence threshold marked with a vertical reference line.
        num_classes: Total number of target classes.
        gold_class_counts: Optional length-``num_classes`` sequence of labeled
            training counts plotted beside pseudo-label counts for balance checks.
        title: Optional figure super-title.
        save_path: Optional file path where the rendered PNG is saved.
        show: If True, display via ``plt.show()``; otherwise close the figure quietly.

    Returns:
        None.
    """
    confs = np.asarray(all_confidences, dtype=np.float32)
    pseudo_counts = (
        np.bincount(pseudo_df["label"].to_numpy(dtype=np.int64), minlength=num_classes)
        if not pseudo_df.empty
        else np.zeros(num_classes, dtype=np.int64)
    )

    fig, (ax_hist, ax_cls) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left panel: confidence histogram + threshold marker
    ax_hist.hist(confs, bins=30, range=(0.0, 1.0), color=PALETTE[0], alpha=0.82, edgecolor="white")
    ax_hist.axvline(
        min_confidence,
        color=PALETTE[7],
        linestyle="--",
        linewidth=2.0,
        label=f"Threshold = {min_confidence:.2f}",
    )
    pct = 100.0 * len(pseudo_df) / max(len(confs), 1)
    ax_hist.set(
        title=f"Teacher Top-1 Confidence ({len(pseudo_df):,}/{len(confs):,} accepted, {pct:.1f}%)",
        xlabel="Blended Top-1 Probability",
        ylabel="Test Images",
        xlim=(0.0, 1.02),
    )
    ax_hist.legend(frameon=True)

    # Right panel: accepted pseudo-label counts per class (optional gold comparison)
    x = np.arange(num_classes)
    if gold_class_counts is not None and len(gold_class_counts) == num_classes:
        gold_arr = np.asarray(gold_class_counts, dtype=np.int64)
        width = 0.40
        ax_cls.bar(x - width / 2, gold_arr, width=width, color=PALETTE[1], alpha=0.85, label="Gold labeled (all folds)")
        ax_cls.bar(x + width / 2, pseudo_counts, width=width, color=PALETTE[0], alpha=0.90, label="Accepted pseudo-labels")
        ax_cls.legend(frameon=True)
    else:
        ax_cls.bar(x, pseudo_counts, color=PALETTE[0], alpha=0.90)

    ax_cls.set(
        title="Per-Class Accepted Pseudo-Labels",
        xlabel="Class",
        ylabel="Image Count",
    )
    ax_cls.set_xticks(x)
    ax_cls.set_xticklabels([str(c) for c in range(num_classes)])
    ax_cls.grid(axis="x", visible=False)

    if title:
        fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def next_version_name(
    parent_dir: Path | str,
    prefix: str = "pseudo_v",
    start: int = 1,
) -> str:
    """Return the next unused integer-suffixed subdirectory name under ``parent_dir``.

    Scans existing subdirectories matching ``^{prefix}(\\d+)$`` and increments the
    highest integer suffix by one so repeated runs never overwrite previous exports.

    Args:
        parent_dir: Parent directory containing versioned run folders.
        prefix: Leading folder-name prefix placed before the version integer.
        start: Initial version number used when no matching folders exist yet.

    Returns:
        Next unused folder name string (for example ``'pseudo_v1'`` or ``'pseudo_v2'``).

    Raises:
        ValueError: If ``prefix`` is empty or ``start < 0``.
    """
    if not prefix:
        raise ValueError("prefix must be a non-empty string.")
    if start < 0:
        raise ValueError(f"start must be >= 0; got {start}.")

    root = Path(parent_dir)
    if not root.is_dir():
        return f"{prefix}{start}"

    pattern = re.compile(rf"^{re.escape(prefix)}(\d+)$")
    versions = [
        int(match.group(1))
        for item in root.iterdir()
        if item.is_dir() and (match := pattern.match(item.name)) is not None
    ]
    next_idx = max(versions) + 1 if versions else start
    return f"{prefix}{next_idx}"


def apply_temperature(
    logits: np.ndarray | torch.Tensor,
    temperature: float,
) -> np.ndarray:
    """Convert raw logits into temperature-scaled softmax probabilities.

    Args:
        logits: 2D array or tensor of raw class logits with shape ``(N, C)``.
        temperature: Strictly positive finite temperature divisor ``T > 0``.

    Returns:
        Float32 probability array of shape ``(N, C)`` with rows summing to ``1.0``.

    Raises:
        ValueError: If ``temperature`` is invalid or ``logits`` is non-2D/non-finite.
    """
    temp_val = float(temperature)
    if not np.isfinite(temp_val) or temp_val <= 0.0:
        raise ValueError(f"temperature must be finite and > 0.0; got {temperature!r}.")
    arr = (
        logits.detach().cpu().numpy()
        if isinstance(logits, torch.Tensor)
        else np.asarray(logits)
    ).astype(np.float64, copy=False)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError(f"Expected 2D logits array (N >= 1, C >= 2); got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError("Logits passed to apply_temperature() contain NaN or infinite values.")

    scaled = arr / temp_val
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    probs = exp_vals / exp_vals.sum(axis=1, keepdims=True)
    return probs.astype(np.float32, copy=False)


def compute_ece(
    probs: np.ndarray | torch.Tensor,
    labels: Sequence[int] | np.ndarray | torch.Tensor,
    n_bins: int = 15,
) -> float:
    """Compute top-1 Expected Calibration Error (ECE) over equal-width confidence bins.

    Args:
        probs: 2D probability array/tensor of shape ``(N, C)``.
        labels: 1D ground-truth integer class labels of length ``N``.
        n_bins: Number of uniform confidence bins in ``[0, 1]`` (default ``15``).

    Returns:
        Scalar Expected Calibration Error in ``[0.0, 1.0]``.

    Raises:
        ValueError: If inputs have mismatched lengths, invalid shapes, non-finite values,
            or ``n_bins < 1``.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1; got {n_bins}.")
    prob_arr = (
        probs.detach().cpu().numpy()
        if isinstance(probs, torch.Tensor)
        else np.asarray(probs)
    ).astype(np.float64, copy=False)
    y_true = (
        labels.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor)
        else np.asarray(labels)
    ).astype(np.int64, copy=False)
    if prob_arr.ndim != 2 or prob_arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D probabilities (N, C); got {prob_arr.shape}.")
    if y_true.ndim != 1 or len(y_true) != prob_arr.shape[0]:
        raise ValueError(
            f"Label length ({len(y_true)}) must match probability rows ({prob_arr.shape[0]})."
        )
    if not np.isfinite(prob_arr).all():
        raise ValueError("Probabilities passed to compute_ece() contain non-finite values.")

    confidences = prob_arr.max(axis=1)
    predictions = prob_arr.argmax(axis=1)
    correct = (predictions == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(len(y_true))
    for bin_idx in range(n_bins):
        lo, hi = edges[bin_idx], edges[bin_idx + 1]
        in_bin = (confidences >= lo) & (confidences <= hi) if bin_idx == 0 else (confidences > lo) & (confidences <= hi)
        count = int(in_bin.sum())
        if count > 0:
            acc_bin = float(correct[in_bin].mean())
            conf_bin = float(confidences[in_bin].mean())
            ece += (count / n_total) * abs(acc_bin - conf_bin)
    return float(ece)


def fit_temperature(
    logits: np.ndarray | torch.Tensor,
    labels: Sequence[int] | np.ndarray | torch.Tensor,
    init_temperature: float = 1.0,
    max_iter: int = 100,
    lr: float = 0.1,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
    n_bins: int = 15,
) -> tuple[float, dict]:
    """Fit a single post-hoc temperature scalar minimizing validation cross-entropy (NLL).

    Optimizes ``log_temp`` with L-BFGS strictly on held-out validation logits so
    single-model argmax predictions remain invariant while probabilities become
    better calibrated for ensembling and pseudo-label confidence thresholding.

    Args:
        logits: 2D array or tensor of raw validation logits with shape ``(N, C)``.
        labels: 1D ground-truth integer validation class labels of length ``N``.
        init_temperature: Initial positive temperature guess (default ``1.0``).
        max_iter: Maximum L-BFGS iterations.
        lr: L-BFGS step size.
        min_temp: Lower bound clamped on the learned temperature.
        max_temp: Upper bound clamped on the learned temperature.
        n_bins: Number of bins used to compute pre/post ECE diagnostics.

    Returns:
        Tuple ``(optimal_temperature, calibration_summary)`` where
        ``calibration_summary`` reports ``temperature``, ``nll_before``,
        ``nll_after``, ``nll_delta``, ``ece_before``, ``ece_after``,
        ``ece_delta``, and ``n_samples``.

    Raises:
        ValueError: If logits/labels are malformed or bounds are invalid.
    """
    if not (np.isfinite(min_temp) and np.isfinite(max_temp) and 0.0 < min_temp < max_temp):
        raise ValueError(f"Expected 0 < min_temp < max_temp; got ({min_temp}, {max_temp}).")
    if not np.isfinite(init_temperature) or init_temperature <= 0.0:
        raise ValueError(f"init_temperature must be finite and > 0.0; got {init_temperature!r}.")

    logits_np = (
        logits.detach().cpu().numpy()
        if isinstance(logits, torch.Tensor)
        else np.asarray(logits)
    ).astype(np.float64, copy=False)
    labels_np = (
        labels.detach().cpu().numpy()
        if isinstance(labels, torch.Tensor)
        else np.asarray(labels)
    ).astype(np.int64, copy=False)

    if logits_np.ndim != 2 or logits_np.shape[0] == 0 or logits_np.shape[1] < 2:
        raise ValueError(f"Expected 2D logits (N >= 1, C >= 2); got {logits_np.shape}.")
    if labels_np.ndim != 1 or len(labels_np) != logits_np.shape[0]:
        raise ValueError(
            f"Label length ({len(labels_np)}) must match logits rows ({logits_np.shape[0]})."
        )
    if not np.isfinite(logits_np).all():
        raise ValueError("Logits passed to fit_temperature() contain NaN or infinite values.")

    logits_t = torch.from_numpy(logits_np)
    labels_t = torch.from_numpy(labels_np)
    nll_before = float(F.cross_entropy(logits_t, labels_t).item())
    probs_before = apply_temperature(logits_np, 1.0)
    ece_before = compute_ece(probs_before, labels_np, n_bins=n_bins)

    clamped_init = float(np.clip(init_temperature, min_temp, max_temp))
    log_temp = nn.Parameter(torch.tensor([math.log(clamped_init)], dtype=torch.float64))
    log_min, log_max = math.log(min_temp), math.log(max_temp)
    optimizer = torch.optim.LBFGS(
        [log_temp],
        lr=float(lr),
        max_iter=int(max_iter),
        line_search_fn="strong_wolfe",
    )

    def _closure() -> torch.Tensor:
        """Evaluate and differentiate cross-entropy loss at the current log-temperature.

        Returns:
            Scalar cross-entropy loss tensor for the L-BFGS line search.
        """
        optimizer.zero_grad()
        temp = torch.exp(log_temp.clamp(min=log_min, max=log_max))
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    optimizer.step(_closure)

    cand_temp = float(torch.exp(log_temp.detach().clamp(min=log_min, max=log_max)).item())
    cand_nll = float(F.cross_entropy(logits_t / cand_temp, labels_t).item())

    # Guarantee post-hoc scaling never degrades validation NLL
    if not np.isfinite(cand_nll) or cand_nll > nll_before + 1e-12:
        opt_temp = 1.0
        nll_after = nll_before
        probs_after = probs_before
        ece_after = ece_before
    else:
        opt_temp = cand_temp
        nll_after = cand_nll
        probs_after = apply_temperature(logits_np, opt_temp)
        ece_after = compute_ece(probs_after, labels_np, n_bins=n_bins)

    summary = {
        "temperature": round(opt_temp, 6),
        "nll_before": round(nll_before, 6),
        "nll_after": round(nll_after, 6),
        "nll_delta": round(nll_after - nll_before, 6),
        "ece_before": round(ece_before, 6),
        "ece_after": round(ece_after, 6),
        "ece_delta": round(ece_after - ece_before, 6),
        "n_samples": int(len(labels_np)),
    }
    return opt_temp, summary


def plot_reliability_diagram(
    probs_before: np.ndarray | torch.Tensor,
    labels: Sequence[int] | np.ndarray | torch.Tensor,
    probs_after: np.ndarray | torch.Tensor | None = None,
    temperature: float | None = None,
    n_bins: int = 15,
    title: str | None = None,
    save_path: Path | str | None = None,
    show: bool = True,
) -> None:
    """Plot a calibration reliability diagram comparing confidence against empirical accuracy.

    Renders one panel when ``probs_after`` is omitted or side-by-side Before vs. After
    panels when post-hoc calibrated probabilities are supplied, annotating ECE on each.

    Args:
        probs_before: 2D uncalibrated probability matrix of shape ``(N, C)``.
        labels: 1D ground-truth integer labels of length ``N``.
        probs_after: Optional 2D calibrated probability matrix of shape ``(N, C)``.
        temperature: Optional temperature value displayed in the calibrated panel title.
        n_bins: Number of uniform confidence bins in ``[0, 1]``.
        title: Optional figure super-title.
        save_path: Optional file path where the rendered PNG is saved.
        show: If True, display via ``plt.show()``; otherwise close quietly.

    Returns:
        None.
    """
    y_true = np.asarray(labels, dtype=np.int64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = 1.0 / n_bins

    panels: list[tuple[str, np.ndarray]] = [("Uncalibrated (T=1.00)", np.asarray(probs_before, dtype=np.float64))]
    if probs_after is not None:
        t_label = f"Calibrated (T={temperature:.3f})" if temperature is not None else "Calibrated"
        panels.append((t_label, np.asarray(probs_after, dtype=np.float64)))

    fig, axes = plt.subplots(1, len(panels), figsize=(6.0 * len(panels), 4.8), squeeze=False)
    for ax, (panel_title, p_arr) in zip(axes[0], panels):
        confs = p_arr.max(axis=1)
        preds = p_arr.argmax(axis=1)
        correct = (preds == y_true).astype(np.float64)
        bin_accs = np.zeros(n_bins, dtype=np.float64)
        bin_counts = np.zeros(n_bins, dtype=np.int64)
        for idx in range(n_bins):
            lo, hi = edges[idx], edges[idx + 1]
            mask = (confs >= lo) & (confs <= hi) if idx == 0 else (confs > lo) & (confs <= hi)
            bin_counts[idx] = int(mask.sum())
            if bin_counts[idx] > 0:
                bin_accs[idx] = float(correct[mask].mean())

        ece = compute_ece(p_arr, y_true, n_bins=n_bins)
        ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", color="gray", linewidth=1.5, label="Perfect calibration")
        non_empty = bin_counts > 0
        ax.bar(
            centers[non_empty],
            bin_accs[non_empty],
            width=width * 0.88,
            color=PALETTE[0],
            alpha=0.82,
            edgecolor="white",
            label="Observed accuracy",
        )
        ax.set(
            title=f"{panel_title}\nECE = {ece:.4f}",
            xlabel="Mean Predicted Confidence",
            ylabel="Empirical Accuracy",
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.02),
        )
        ax.legend(loc="upper left", frameon=True)

    if title:
        fig.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()
    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def to_json_safe(obj: object) -> object:
    """Recursively convert paths, tensors, NumPy scalars/arrays, and sets for JSON serialization.

    Args:
        obj: Arbitrary Python object, container, path, NumPy value, or PyTorch tensor.

    Returns:
        JSON-serializable Python representation of ``obj``.
    """
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [to_json_safe(v) for v in sorted(obj, key=str)]
    return obj


def _resolve_package_version(repo_root: Path | None = None) -> str | None:
    """Read the project version string from ``pyproject.toml`` or installed package metadata.

    Args:
        repo_root: Optional repository root directory containing ``pyproject.toml``.

    Returns:
        Semantic version string if found, otherwise ``None``.
    """
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    pyproject_path = root / "pyproject.toml"
    if pyproject_path.is_file():
        try:
            with pyproject_path.open("rb") as fh:
                data = tomllib.load(fh)
            version = data.get("project", {}).get("version")
            if isinstance(version, str) and version.strip():
                return version.strip()
        except (OSError, tomllib.TOMLDecodeError):
            pass
    try:
        return importlib.metadata.version("noisy-star-image-classifier")
    except importlib.metadata.PackageNotFoundError:
        return None


def _collect_git_metadata(repo_root: Path | None = None) -> dict[str, object]:
    """Safely query git commit SHA, branch name, and dirty working-tree status.

    Args:
        repo_root: Optional repository directory where git commands are executed.

    Returns:
        Dictionary with keys ``git_sha``, ``git_branch``, and ``git_dirty`` (values
        default to ``None`` if git or repository metadata is unavailable).
    """
    cwd = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]

    def _run_git(args: list[str]) -> str | None:
        """Execute a short git subcommand and return stripped stdout or ``None``."""
        try:
            proc = subprocess.run(
                ["git", *args],
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
        return None

    sha = _run_git(["rev-parse", "HEAD"])
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"])
    status_out = _run_git(["status", "--porcelain"])
    dirty = bool(status_out) if status_out is not None else None
    return {
        "git_sha": sha,
        "git_branch": branch,
        "git_dirty": dirty,
    }


def collect_run_metadata(
    device: torch.device | str | None = None,
    repo_root: Path | None = None,
) -> dict[str, object]:
    """Capture UTC timestamp, code version, git state, and runtime hardware/software specs.

    Args:
        device: Optional active PyTorch compute device recorded for the run.
        repo_root: Optional repository root directory used for ``pyproject.toml``
            and git inspection.

    Returns:
        JSON-serializable provenance dictionary suitable for storing inside checkpoints,
        summary JSON files, and append-only ``experiments.jsonl`` logs.
    """
    try:
        import torchvision

        torchvision_version: str | None = str(torchvision.__version__)
    except ImportError:
        torchvision_version = None

    cuda_available = bool(torch.cuda.is_available())
    resolved_device = str(device) if device is not None else ("cuda" if cuda_available else "cpu")

    gpu_name: str | None = None
    gpu_memory_gb: float | None = None
    if cuda_available:
        try:
            dev_idx = (
                device.index
                if isinstance(device, torch.device) and device.type == "cuda" and device.index is not None
                else torch.cuda.current_device()
            )
            props = torch.cuda.get_device_properties(dev_idx)
            gpu_name = str(props.name)
            gpu_memory_gb = round(float(props.total_memory) / float(1024**3), 2)
        except Exception:
            gpu_name = None
            gpu_memory_gb = None

    cudnn_ver = torch.backends.cudnn.version() if hasattr(torch.backends, "cudnn") else None
    git_meta = _collect_git_metadata(repo_root=repo_root)
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "package_version": _resolve_package_version(repo_root=repo_root),
        **git_meta,
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "torchvision_version": torchvision_version,
        "numpy_version": str(np.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": int(cudnn_ver) if cudnn_ver is not None else None,
        "device": resolved_device,
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "gpu_memory_gb": gpu_memory_gb,
        "os": f"{platform.system()} {platform.release()}",
        "cpu_count": os.cpu_count(),
    }


def format_folds_tag(folds: Sequence[int]) -> str:
    """Format a sequence of CV fold indices into a compact filesystem-safe tag.

    Single folds format as ``'fold1'``; contiguous ranges format as ``'folds0-4'``;
    non-contiguous subsets format as ``'folds0_2_4'``.

    Args:
        folds: Non-empty sequence of integer fold indices.

    Returns:
        Compact fold identifier string for run directory names.

    Raises:
        ValueError: If ``folds`` is empty.
    """
    unique_folds = sorted({int(f) for f in folds})
    if not unique_folds:
        raise ValueError("format_folds_tag() requires at least one fold index.")
    if len(unique_folds) == 1:
        return f"fold{unique_folds[0]}"
    if unique_folds == list(range(unique_folds[0], unique_folds[-1] + 1)):
        return f"folds{unique_folds[0]}-{unique_folds[-1]}"
    return "folds" + "_".join(str(f) for f in unique_folds)


def append_experiment_log(
    log_path: Path | str,
    record: dict[str, object],
) -> Path:
    """Append a single timestamped JSON record to an append-only ``.jsonl`` ledger.

    Ensures parent directories exist and guarantees a top-level UTC ISO-8601
    ``'timestamp'`` key on every persisted line.

    Args:
        log_path: Target ``.jsonl`` file path (created if it does not exist).
        record: Experiment dictionary to serialize as one JSON line.

    Returns:
        Resolved ``Path`` of the updated JSONL ledger file.
    """
    out_path = Path(log_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    entry = dict(record)
    if not entry.get("timestamp"):
        meta = entry.get("metadata")
        if isinstance(meta, dict) and meta.get("timestamp"):
            entry["timestamp"] = meta["timestamp"]
        else:
            entry["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = json.dumps(to_json_safe(entry), ensure_ascii=False)
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")
    return out_path
