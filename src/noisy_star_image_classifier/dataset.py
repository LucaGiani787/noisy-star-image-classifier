"""Data loaders, PyTorch Dataset classes, and image transform pipelines.

Target inputs: 256x256 RGB astronomical images (10 classes: 0..9).
Prefer lazy disk-backed loading with DataLoader(..., pin_memory=True) and
strictly fit any dataset-specific normalization on training folds only.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as transforms

from noisy_star_image_classifier.utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    compute_dataset_rgb_stats,
    image_path,
)

# Allowed fold-specific train-only quality flags exported in data_quality.csv
VALID_TRAIN_ONLY_ISSUES: frozenset[str] = frozenset(
    {"high_noise", "high_brightness", "label_conflict"}
)
VALID_NORMALIZATIONS: frozenset[str] = frozenset({"imagenet", "dataset"})
ATOMIC_AUGMENTATION_FAMILIES: frozenset[str] = frozenset(
    {"geometric", "photometric", "erasing", "cutouts"}
)
AUGMENTATION_SHORTCUTS: dict[str, tuple[str, ...]] = {
    "none": (),
    "three_families": ("geometric", "photometric", "erasing"),
    "all": ("geometric", "photometric", "erasing", "cutouts"),
}
VALID_AUGMENTATION_PRESETS: frozenset[str] = (
    ATOMIC_AUGMENTATION_FAMILIES | frozenset(AUGMENTATION_SHORTCUTS)
)
VALID_TTA_MODES: frozenset[str] = frozenset({"none", "mirror", "flips", "rot90", "d4"})


def _resolve_val_flagged_ids(
    meta_dir: Path,
    folds_df: pd.DataFrame,
    val_df: pd.DataFrame,
    fold: int,
    requested: set[str],
) -> set[str]:
    """Identify validation image IDs matching requested quality issues using training-derived cutoffs.

    Applies fold ``fold``'s training-set thresholds from ``cleaning_thresholds.csv``
    to ``image_stats.csv`` for ``'high_noise'`` and ``'high_brightness'`` (preventing
    validation quantile leakage) and checks multi-label near-duplicate groups in
    ``folds_df`` for ``'label_conflict'``.

    Args:
        meta_dir: Directory containing ``cleaning_thresholds.csv`` and ``image_stats.csv``.
        folds_df: Full CV folds DataFrame containing ``'id'``, ``'label'``, and ``'group_id'``.
        val_df: Validation-fold subset DataFrame to screen.
        fold: Zero-based validation fold index whose training thresholds are applied.
        requested: Non-empty set of issue names validated against ``VALID_TRAIN_ONLY_ISSUES``.

    Returns:
        Set of string image IDs from ``val_df`` flagged by at least one issue in ``requested``.

    Raises:
        ValueError: If no threshold row exists for ``fold`` in ``cleaning_thresholds.csv``.
    """
    flagged_ids: set[str] = set()

    if "high_noise" in requested or "high_brightness" in requested:
        thr_df = pd.read_csv(meta_dir / "cleaning_thresholds.csv")
        thr_rows = thr_df.loc[thr_df["fold"] == fold]
        if thr_rows.empty:
            raise ValueError(
                f"No threshold entry found for fold {fold} in {meta_dir / 'cleaning_thresholds.csv'}."
            )
        noise_thr = float(thr_rows.iloc[0]["noise_threshold"])
        bright_thr = float(thr_rows.iloc[0]["brightness_threshold"])

        stats_df = pd.read_csv(meta_dir / "image_stats.csv", dtype={"id": str})
        val_stats = val_df[["id"]].merge(
            stats_df[["id", "noise_est", "brightness"]],
            on="id",
            how="left",
            validate="one_to_one",
        )
        if "high_noise" in requested:
            flagged_ids.update(val_stats.loc[val_stats["noise_est"] > noise_thr, "id"].tolist())
        if "high_brightness" in requested:
            flagged_ids.update(val_stats.loc[val_stats["brightness"] > bright_thr, "id"].tolist())

    if "label_conflict" in requested:
        labels_per_group = folds_df.groupby("group_id")["label"].nunique()
        conflict_groups = set(labels_per_group[labels_per_group > 1].index)
        flagged_ids.update(val_df.loc[val_df["group_id"].isin(conflict_groups), "id"].tolist())

    return flagged_ids


def load_fold_split(
    metadata_dir: Path,
    fold: int,
    exclude_issues: Sequence[str] | None = None,
    exclude_val_issues: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load ``(train_df, val_df)`` for a CV fold with optional train/validation quality filters.

    Filters ``train_df`` using fold-specific ``train_only`` rows from
    ``data_quality.csv`` when ``exclude_issues`` is provided, and optionally
    filters ``val_df`` using the fold's training-derived thresholds from
    ``cleaning_thresholds.csv`` when ``exclude_val_issues`` is provided.

    Args:
        metadata_dir: Directory containing ``folds.csv``, ``data_quality.csv``,
            ``cleaning_thresholds.csv``, and ``image_stats.csv``.
        fold: Zero-based cross-validation fold index.
        exclude_issues: Optional quality issue names to drop from ``train_df`` only.
        exclude_val_issues: Optional quality issue names to drop from ``val_df`` only
            (evaluated strictly with fold ``fold``'s training thresholds).

    Returns:
        Tuple ``(train_df, val_df)`` with disjoint image IDs and disjoint duplicate groups.

    Raises:
        ValueError: If ``fold`` is invalid, any issue name is unknown, or filtering
            empties ``train_df`` or ``val_df``.
    """
    meta_dir = Path(metadata_dir)
    folds_df = pd.read_csv(meta_dir / "folds.csv", dtype={"id": str, "group_id": str})

    available_folds = sorted(folds_df["fold"].unique().tolist())
    if fold not in available_folds:
        raise ValueError(f"Invalid fold {fold!r}; expected one of {available_folds}.")

    # Partition into training split (all other folds) and validation fold
    train_df = folds_df[folds_df["fold"] != fold].copy().reset_index(drop=True)
    val_df = folds_df[folds_df["fold"] == fold].copy().reset_index(drop=True)

    # Optionally exclude train_only quality-flagged images from train_df
    if exclude_issues:
        requested = set(exclude_issues)
        unknown = requested - VALID_TRAIN_ONLY_ISSUES
        if unknown:
            raise ValueError(
                f"Unknown train_only issue(s): {sorted(unknown)}. "
                f"Valid choices: {sorted(VALID_TRAIN_ONLY_ISSUES)}."
            )

        quality_df = pd.read_csv(meta_dir / "data_quality.csv", dtype={"id": str})
        mask = (
            (quality_df["scope"] == "train_only")
            & (quality_df["fold"] == fold)
            & (quality_df["issue"].isin(requested))
        )
        flagged_ids = set(quality_df.loc[mask, "id"])

        # Guardrail: train_only flags must never intersect the validation fold
        assert set(val_df["id"]).isdisjoint(flagged_ids), (
            f"Validation leakage detected for fold {fold} with issues {sorted(requested)}."
        )
        train_df = train_df[~train_df["id"].isin(flagged_ids)].reset_index(drop=True)
        if train_df.empty:
            raise ValueError(f"Filtering train_df with exclude_issues={sorted(requested)} left 0 rows.")

    # Optionally exclude quality-flagged outliers from val_df using fold-aligned training cutoffs
    if exclude_val_issues:
        val_requested = set(exclude_val_issues)
        val_unknown = val_requested - VALID_TRAIN_ONLY_ISSUES
        if val_unknown:
            raise ValueError(
                f"Unknown validation issue(s): {sorted(val_unknown)}. "
                f"Valid choices: {sorted(VALID_TRAIN_ONLY_ISSUES)}."
            )
        val_flagged_ids = _resolve_val_flagged_ids(
            meta_dir=meta_dir,
            folds_df=folds_df,
            val_df=val_df,
            fold=fold,
            requested=val_requested,
        )
        val_df = val_df[~val_df["id"].isin(val_flagged_ids)].reset_index(drop=True)
        if val_df.empty:
            raise ValueError(
                f"Filtering val_df with exclude_val_issues={sorted(val_requested)} left 0 rows."
            )

    # Anti-leakage guardrails: disjoint image IDs and disjoint near-duplicate groups
    assert set(train_df["id"]).isdisjoint(set(val_df["id"]))
    assert set(train_df["group_id"]).isdisjoint(set(val_df["group_id"]))
    return train_df, val_df


def load_test_index(
    metadata_dir: Path,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    """Load the test image index in exact Kaggle submission ID order.

    Reads ``test_index.csv`` from ``metadata_dir`` when available, or falls back
    to reconstructing paths from ``data_dir / 'sample_submission.csv'``.

    Args:
        metadata_dir: Directory containing exported EDA metadata CSV tables.
        data_dir: Optional raw competition data directory used as fallback if
            ``test_index.csv`` is absent.

    Returns:
        DataFrame with columns ``['id', 'relative_path']`` in submission order.

    Raises:
        FileNotFoundError: If ``test_index.csv`` is missing and ``data_dir`` is ``None``.
    """
    test_index_path = Path(metadata_dir) / "test_index.csv"
    if test_index_path.is_file():
        test_df = pd.read_csv(test_index_path, dtype={"id": str})
    elif data_dir is not None:
        sub_df = pd.read_csv(Path(data_dir) / "sample_submission.csv", dtype={"id": str})
        test_df = sub_df[["id"]].copy()
        test_df["relative_path"] = "test/" + test_df["id"] + ".png"
    else:
        raise FileNotFoundError(
            f"Could not find {test_index_path} and no fallback `data_dir` was provided."
        )

    assert test_df["id"].is_unique, "Duplicate IDs found in test index."
    return test_df[["id", "relative_path"]].reset_index(drop=True)


def compute_fold_rgb_stats(
    metadata_dir: Path,
    train_df: pd.DataFrame,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Compute exact per-channel RGB mean and std strictly over ``train_df``.

    Merges ``train_df`` IDs against ``image_stats.csv`` and pools channel
    moments via the law of total variance without touching validation samples.

    Args:
        metadata_dir: Directory containing ``image_stats.csv``.
        train_df: Training-fold DataFrame containing an ``'id'`` column.

    Returns:
        Tuple ``(mean_rgb, std_rgb)`` of 3-float tuples in ``[0, 1]`` scale.
    """
    stats_df = pd.read_csv(Path(metadata_dir) / "image_stats.csv", dtype={"id": str})
    fold_stats = train_df[["id"]].merge(stats_df, on="id", how="left", validate="one_to_one")

    required_cols = ["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b"]
    assert fold_stats[required_cols].notna().all().all(), (
        "Missing RGB statistics for one or more images in `train_df`."
    )

    mean_rgb, std_rgb = compute_dataset_rgb_stats(fold_stats)
    return (
        (float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2])),
        (float(std_rgb[0]), float(std_rgb[1]), float(std_rgb[2])),
    )


def get_normalization_stats(
    normalization: str = "imagenet",
    metadata_dir: Path | None = None,
    train_df: pd.DataFrame | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Return `(mean, std)` RGB normalization stats for `'imagenet'` or fold-specific `'dataset'`.

    Use `'imagenet'` by default for pretrained backbones, or `'dataset'` to ablate
    fold-specific astronomical RGB statistics when fine-tuning or training from scratch.
    """
    if normalization == "imagenet":
        return IMAGENET_MEAN, IMAGENET_STD
    if normalization == "dataset":
        if metadata_dir is None or train_df is None:
            raise ValueError(
                "`metadata_dir` and `train_df` are required when `normalization='dataset'`."
            )
        return compute_fold_rgb_stats(metadata_dir, train_df)
    raise ValueError(
        f"Unknown normalization {normalization!r}. Valid choices: {sorted(VALID_NORMALIZATIONS)}."
    )


class StarImageDataset(Dataset):
    """Lazy disk-backed 256x256 RGB image dataset for training, validation, and test inference.

    Output tuple depends on `(labeled, return_id)`:
      - `(True, False)`:  `(image, label)` for standard training/validation loops.
      - `(True, True)`:   `(image, label, sample_id)` for OOF prediction tracking.
      - `(False, True)`:  `(image, sample_id)` for unlabeled test inference.
      - `(False, False)`: `image` only.
    """

    def __init__(
        self,
        data_dir: Path,
        df: pd.DataFrame,
        split: str = "train",
        transform: Callable | None = None,
        labeled: bool = True,
        return_id: bool = False,
    ) -> None:
        """Initialize the lazy disk-backed dataset from an index DataFrame.

        Args:
            data_dir: Root directory containing ``train/`` and ``test/`` image folders.
            df: DataFrame with an ``'id'`` column (plus ``'label'`` when ``labeled=True``
                and optionally ``'relative_path'``).
            split: Subdirectory name under ``data_dir`` used when ``'relative_path'``
                is absent.
            transform: Optional callable applied to each decoded RGB ``PIL.Image``.
            labeled: Whether to load and return integer class labels.
            return_id: Whether to include the string image ID in each returned item.

        Raises:
            ValueError: If required columns (``'id'``, or ``'label'`` when labeled) are missing.
        """
        if "id" not in df.columns:
            raise ValueError("Input DataFrame must contain an 'id' column.")
        if labeled and "label" not in df.columns:
            raise ValueError("Labeled dataset requires a 'label' column in `df`.")

        root = Path(data_dir)
        self.ids: list[str] = df["id"].astype(str).tolist()
        if "relative_path" in df.columns:
            self.paths: list[Path] = [root / str(p) for p in df["relative_path"].tolist()]
        else:
            self.paths = [image_path(root, split, img_id) for img_id in self.ids]

        self.labels: torch.Tensor | None = (
            torch.tensor(df["label"].astype(int).to_numpy(), dtype=torch.long) if labeled else None
        )
        self.transform = transform
        self.labeled = labeled
        self.return_id = return_id

    def __len__(self) -> int:
        """Return the number of images indexed by this dataset.

        Returns:
            Total sample count.
        """
        return len(self.ids)

    def __getitem__(self, idx: int):
        """Decode and transform a single RGB image from disk by index.

        Args:
            idx: Zero-based sample index.

        Returns:
            Depending on ``(labeled, return_id)``: ``(image, label)``,
            ``(image, label, id)``, ``(image, id)``, or ``image``.
        """
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
            if self.transform is not None:
                image = self.transform(rgb)
            else:
                # Default fallback: CHW float32 tensor scaled to [0, 1]
                arr = np.asarray(rgb, dtype=np.uint8).copy()
                image = torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0

        if self.labeled:
            assert self.labels is not None
            label = self.labels[idx]
            if self.return_id:
                return image, label, self.ids[idx]
            return image, label

        if self.return_id:
            return image, self.ids[idx]
        return image


class RandomRot90(nn.Module):
    """Lossless random rotation by 0, 90, 180, or 270 degrees (pickle-safe for DataLoader workers)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Rotate an image tensor randomly by 0, 90, 180, or 270 degrees.

        Args:
            x: Tensor whose last two dimensions are spatial height and width.

        Returns:
            Rotated tensor of the same shape and dtype as ``x``.
        """
        k = int(torch.randint(0, 4, (1,)).item())
        return torch.rot90(x, k=k, dims=(-2, -1)) if k > 0 else x


def get_eval_transforms(
    image_size: int = 256,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> transforms.Compose:
    """Build deterministic preprocessing for validation and test inference.

    Converts a PIL image into a ``[0, 1]`` float32 CHW tensor (resizing only
    when ``image_size != 256``) and applies per-channel normalization.

    Args:
        image_size: Target square spatial resolution in pixels.
        mean: Per-channel RGB normalization mean.
        std: Per-channel RGB normalization standard deviation.

    Returns:
        Composed ``torchvision.transforms.v2`` transform pipeline.
    """
    ops: list[Callable] = [transforms.ToImage()]
    if image_size != 256:
        ops.append(transforms.Resize((image_size, image_size), antialias=True))
    ops.extend(
        [
            transforms.ToDtype(torch.float32, scale=True),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return transforms.Compose(ops)


def _resolve_augmentation_families(preset: str | Sequence[str]) -> frozenset[str]:
    """Resolve an augmentation preset name or family sequence into atomic family names.

    Args:
        preset: Single atomic family name, shortcut name (``'none'``,
            ``'three_families'``, ``'all'``), or sequence combining family names.

    Returns:
        Frozen set of active atomic augmentation family identifiers.

    Raises:
        ValueError: If any preset/family name is unknown or ``'none'`` is mixed
            inside a sequence.
    """
    if isinstance(preset, str):
        if preset in AUGMENTATION_SHORTCUTS:
            return frozenset(AUGMENTATION_SHORTCUTS[preset])
        if preset in ATOMIC_AUGMENTATION_FAMILIES:
            return frozenset({preset})
        raise ValueError(
            f"Unknown augmentation preset {preset!r}. "
            f"Valid choices: {sorted(VALID_AUGMENTATION_PRESETS)}."
        )

    families: set[str] = set()
    for item in preset:
        if item == "none":
            raise ValueError("Do not mix 'none' inside a sequence of augmentation families.")
        if item in AUGMENTATION_SHORTCUTS:
            families.update(AUGMENTATION_SHORTCUTS[item])
        elif item in ATOMIC_AUGMENTATION_FAMILIES:
            families.add(item)
        else:
            raise ValueError(
                f"Unknown augmentation family {item!r}. "
                f"Valid atomic families: {sorted(ATOMIC_AUGMENTATION_FAMILIES)}."
            )
    return frozenset(families)


def get_train_transforms(
    image_size: int = 256,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    preset: str | Sequence[str] = "geometric",
    normalization: str = "imagenet",
    *,
    hflip_p: float = 0.5,
    vflip_p: float = 0.5,
    rot90: bool = True,
    degrees: float = 15.0,
    translate: tuple[float, float] | None = (0.1, 0.1),
    scale: tuple[float, float] | None = (0.9, 1.1),
    brightness: float = 0.2,
    contrast: float = 0.2,
    saturation: float = 0.2,
    hue: float = 0.0,
    erasing_p: float = 0.5,
    erasing_scale: tuple[float, float] = (0.02, 0.15),
    num_cutouts: int = 3,
    cutout_p: float = 0.5,
    cutout_scale: tuple[float, float] = (0.005, 0.02),
) -> transforms.Compose:
    """Build a composable training transform pipeline with optional per-transform overrides.

    `preset` accepts:
      - An atomic family: `'geometric'`, `'photometric'`, `'erasing'`, `'cutouts'`.
      - A shortcut: `'none'`, `'three_families'`, `'all'`.
      - Any sequence of families, e.g. `['geometric', 'photometric']`.

    Erasing placement rule:
      - `erasing` (`value=0.0`): applied before `Normalize` when `normalization='imagenet'`
        (pure black sky patch), and after `Normalize` when `normalization='dataset'` (channel mean).
      - `cutouts` (`value='random'`): always applied after `Normalize` because torchvision
        samples standard normal N(0, 1) noise.
    """
    if normalization not in VALID_NORMALIZATIONS:
        raise ValueError(
            f"Unknown normalization {normalization!r}. "
            f"Valid choices: {sorted(VALID_NORMALIZATIONS)}."
        )

    families = _resolve_augmentation_families(preset)

    ops: list[Callable] = [transforms.ToImage()]
    if image_size != 256:
        ops.append(transforms.Resize((image_size, image_size), antialias=True))
    ops.append(transforms.ToDtype(torch.float32, scale=True))

    # 1. Geometric family (applied on [0, 1] float tensors)
    if "geometric" in families:
        if hflip_p > 0.0:
            ops.append(transforms.RandomHorizontalFlip(p=hflip_p))
        if vflip_p > 0.0:
            ops.append(transforms.RandomVerticalFlip(p=vflip_p))
        if rot90:
            ops.append(RandomRot90())
        if degrees > 0.0 or translate is not None or scale is not None:
            ops.append(transforms.RandomAffine(degrees=degrees, translate=translate, scale=scale))

    # 2. Photometric family (applied on [0, 1] float tensors)
    if "photometric" in families and any(v > 0.0 for v in (brightness, contrast, saturation, hue)):
        ops.append(
            transforms.ColorJitter(
                brightness=brightness,
                contrast=contrast,
                saturation=saturation,
                hue=hue,
            )
        )

    # 3a. Solid random erasing BEFORE Normalize when using ImageNet stats (black sky fill)
    if "erasing" in families and erasing_p > 0.0 and normalization == "imagenet":
        ops.append(transforms.RandomErasing(p=erasing_p, scale=erasing_scale, value=0.0))

    # 4. Channel normalization
    ops.append(transforms.Normalize(mean=list(mean), std=list(std)))

    # 3b. Solid random erasing AFTER Normalize when using dataset stats (dark channel-mean fill)
    if "erasing" in families and erasing_p > 0.0 and normalization == "dataset":
        ops.append(transforms.RandomErasing(p=erasing_p, scale=erasing_scale, value=0.0))

    # 5. Small random-noise cutouts ALWAYS AFTER Normalize (torchvision draws N(0, 1) noise)
    if "cutouts" in families and num_cutouts > 0 and cutout_p > 0.0:
        for _ in range(num_cutouts):
            ops.append(transforms.RandomErasing(p=cutout_p, scale=cutout_scale, value="random"))

    return transforms.Compose(ops)


def get_tta_views(images: torch.Tensor, mode: str = "d4") -> list[torch.Tensor]:
    """Generate deterministic Test-Time Augmentation views for an image tensor.

    Args:
        images: Image tensor of shape ``(..., H, W)``.
        mode: Symmetry group preset in ``VALID_TTA_MODES`` (``'none'``,
            ``'mirror'``, ``'flips'``, ``'rot90'``, or full 8-view ``'d4'``).

    Returns:
        List of deterministically transformed tensors matching the shape of ``images``.

    Raises:
        ValueError: If ``mode`` is not in ``VALID_TTA_MODES``.
    """
    if mode not in VALID_TTA_MODES:
        raise ValueError(f"Unknown TTA mode {mode!r}. Valid choices: {sorted(VALID_TTA_MODES)}.")

    if mode == "none":
        return [images]
    if mode == "mirror":
        return [images, images.flip(-1)]
    if mode == "flips":
        return [images, images.flip(-1), images.flip(-2), images.flip(-1).flip(-2)]
    if mode == "rot90":
        return [images] + [torch.rot90(images, k=k, dims=(-2, -1)) for k in (1, 2, 3)]

    # Full D4 dihedral group: 4 lossless 90-degree rotations x {original, horizontal flip}
    flipped = images.flip(-1)
    return [images, flipped] + [
        torch.rot90(base, k=k, dims=(-2, -1))
        for k in (1, 2, 3)
        for base in (images, flipped)
    ]


def _seed_worker(worker_id: int) -> None:
    """Seed Python and NumPy deterministically inside each DataLoader worker process.

    Top-level function so Windows ``spawn`` multiprocessing can pickle it safely.

    Args:
        worker_id: Zero-based worker index supplied by PyTorch ``DataLoader``.

    Returns:
        None.
    """
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def compute_class_weights(
    labels: Sequence[int] | np.ndarray,
    num_classes: int = 10,
) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights strictly from training labels.

    Uses the standard balanced formula ``N / (K * N_c)`` for each class ``c``.

    Args:
        labels: Integer training-fold class labels.
        num_classes: Total number of classes ``K``.

    Returns:
        Float32 tensor of shape ``(num_classes,)`` suitable for ``CrossEntropyLoss(weight=...)``.

    Raises:
        ValueError: If any class has zero samples in ``labels``.
    """
    label_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(label_arr, minlength=num_classes)
    if np.any(counts == 0):
        raise ValueError(
            f"Cannot compute balanced class weights with empty class(es): {counts.tolist()}"
        )
    weights = len(label_arr) / (num_classes * counts.astype(np.float64))
    return torch.tensor(weights, dtype=torch.float32)


def create_fold_dataloaders(
    data_dir: Path,
    metadata_dir: Path,
    fold: int,
    batch_size: int = 32,
    eval_batch_size: int | None = None,
    image_size: int = 256,
    augmentation: str | Sequence[str] = "geometric",
    exclude_issues: Sequence[str] | None = None,
    exclude_val_issues: Sequence[str] | None = None,
    normalization: str = "imagenet",
    num_classes: int = 10,
    num_workers: int = 0,
    pin_memory: bool | None = None,
    drop_last: bool = False,
    val_return_id: bool = False,
    seed: int = 42,
    **augmentation_kwargs,
) -> tuple[DataLoader, DataLoader, dict]:
    """Build reproducible ``(train_loader, val_loader, split_info)`` for a single CV fold.

    Supports independent train-split filtering (``exclude_issues``) and
    leak-free validation-split filtering (``exclude_val_issues``). Extra keyword
    arguments (``augmentation_kwargs``) are forwarded directly to
    ``get_train_transforms()``.

    Args:
        data_dir: Root directory containing competition ``train/`` PNG images.
        metadata_dir: Directory containing exported EDA metadata CSV tables.
        fold: Zero-based cross-validation fold index.
        batch_size: Mini-batch size for ``train_loader``.
        eval_batch_size: Optional mini-batch size for ``val_loader`` (defaults to ``batch_size``).
        image_size: Target square spatial resolution in pixels.
        augmentation: Augmentation preset shortcut or sequence of atomic family names.
        exclude_issues: Optional quality flags removed from ``train_df`` only.
        exclude_val_issues: Optional quality flags removed from ``val_df`` only
            using fold-aligned training thresholds.
        normalization: Normalization mode (``'imagenet'`` or ``'dataset'``).
        num_classes: Total number of target classes.
        num_workers: Number of DataLoader background worker processes.
        pin_memory: Optional CUDA pinned-memory override; defaults to ``torch.cuda.is_available()``.
        drop_last: Whether ``train_loader`` drops an incomplete trailing mini-batch.
        val_return_id: Whether ``val_loader`` yields ``(image, label, id)`` triples.
        seed: Base random seed combined with ``fold`` for deterministic shuffling.
        **augmentation_kwargs: Per-transform overrides forwarded to ``get_train_transforms()``.

    Returns:
        Tuple ``(train_loader, val_loader, split_info)`` where ``split_info``
        records sample counts, active exclusion lists, normalization statistics,
        per-class counts, and balanced class weights.
    """
    train_df, val_df = load_fold_split(
        metadata_dir,
        fold=fold,
        exclude_issues=exclude_issues,
        exclude_val_issues=exclude_val_issues,
    )
    mean, std = get_normalization_stats(
        normalization=normalization,
        metadata_dir=metadata_dir,
        train_df=train_df,
    )

    train_tf = get_train_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
        preset=augmentation,
        normalization=normalization,
        **augmentation_kwargs,
    )
    eval_tf = get_eval_transforms(image_size=image_size, mean=mean, std=std)

    train_ds = StarImageDataset(
        data_dir,
        train_df,
        split="train",
        transform=train_tf,
        labeled=True,
        return_id=False,
    )
    val_ds = StarImageDataset(
        data_dir,
        val_df,
        split="train",
        transform=eval_tf,
        labeled=True,
        return_id=val_return_id,
    )

    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    val_bs = eval_batch_size if eval_batch_size is not None else batch_size
    generator = torch.Generator().manual_seed(seed + fold)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        drop_last=drop_last,
        worker_init_fn=_seed_worker,
        generator=generator,
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=val_bs,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        worker_init_fn=_seed_worker,
        persistent_workers=(num_workers > 0),
    )

    train_labels = train_df["label"].to_numpy()
    val_labels = val_df["label"].to_numpy()
    split_info = {
        "fold": fold,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "exclude_issues": list(exclude_issues) if exclude_issues else [],
        "exclude_val_issues": list(exclude_val_issues) if exclude_val_issues else [],
        "normalization": normalization,
        "mean": mean,
        "std": std,
        "image_size": image_size,
        "augmentation": augmentation,
        "train_class_counts": np.bincount(train_labels, minlength=num_classes).tolist(),
        "val_class_counts": np.bincount(val_labels, minlength=num_classes).tolist(),
        "class_weights": compute_class_weights(train_labels, num_classes=num_classes),
    }
    return train_loader, val_loader, split_info


def create_test_dataloader(
    data_dir: Path,
    metadata_dir: Path,
    batch_size: int = 64,
    image_size: int = 256,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    num_workers: int = 0,
    pin_memory: bool | None = None,
) -> DataLoader:
    """Build a deterministic, unshuffled test DataLoader in Kaggle submission order.

    Args:
        data_dir: Root directory containing the competition ``test/`` PNGs.
        metadata_dir: Directory containing ``test_index.csv``.
        batch_size: Number of test images per batch.
        image_size: Target spatial resolution matching the trained model.
        mean: Per-channel RGB normalization mean used during training.
        std: Per-channel RGB normalization std used during training.
        num_workers: Number of background worker processes.
        pin_memory: Optional override for CUDA pinned memory; defaults to
            ``torch.cuda.is_available()``.

    Returns:
        Unshuffled ``DataLoader`` yielding ``(images, ids)`` aligned 1-to-1 with
        ``test_index.csv``.
    """
    test_df = load_test_index(metadata_dir, data_dir=data_dir)
    eval_tf = get_eval_transforms(image_size=image_size, mean=mean, std=std)
    test_ds = StarImageDataset(
        data_dir,
        test_df,
        split="test",
        transform=eval_tf,
        labeled=False,
        return_id=True,
    )
    use_pin_memory = torch.cuda.is_available() if pin_memory is None else pin_memory
    return DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        worker_init_fn=_seed_worker,
        persistent_workers=(num_workers > 0),
    )
