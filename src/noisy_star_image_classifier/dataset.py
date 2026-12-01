"""Data loaders, PyTorch Dataset classes, and image transform pipelines.

Target inputs: 256x256 RGB astronomical images (10 classes: 0..9).
Prefer lazy disk-backed loading with DataLoader(..., pin_memory=True) and
strictly fit any dataset-specific normalization on training folds only.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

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


def load_fold_split(
    metadata_dir: Path,
    fold: int,
    exclude_issues: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load `(train_df, val_df)` for a given CV `fold` with optional train-only cleaning filters.

    Validation folds remain strictly fixed; any flags specified in `exclude_issues`
    are removed from `train_df` only.
    """
    meta_dir = Path(metadata_dir)
    folds_df = pd.read_csv(meta_dir / "folds.csv", dtype={"id": str, "group_id": str})

    available_folds = sorted(folds_df["fold"].unique().tolist())
    if fold not in available_folds:
        raise ValueError(f"Invalid fold {fold!r}; expected one of {available_folds}.")

    # Partition into training split (all other folds) and fixed validation fold
    train_df = folds_df[folds_df["fold"] != fold].copy().reset_index(drop=True)
    val_df = folds_df[folds_df["fold"] == fold].copy().reset_index(drop=True)

    # Optionally exclude train_only quality-flagged images for this specific fold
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

    # Anti-leakage guardrails: disjoint image IDs and disjoint near-duplicate groups
    assert set(train_df["id"]).isdisjoint(set(val_df["id"]))
    assert set(train_df["group_id"]).isdisjoint(set(val_df["group_id"]))
    return train_df, val_df


def load_test_index(
    metadata_dir: Path,
    data_dir: Path | None = None,
) -> pd.DataFrame:
    """Load the test image index in exact Kaggle submission ID order."""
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
    """Compute exact per-channel RGB mean and std strictly over `train_df` using `image_stats.csv`."""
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
        return len(self.ids)

    def __getitem__(self, idx: int):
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
