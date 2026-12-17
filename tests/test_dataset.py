"""Synthetic unit tests for dataset transforms, TTA views, and lazy disk loading."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import tv_tensors

from noisy_star_image_classifier.dataset import (
    GammaStretch,
    RandomRot90,
    StarImageDataset,
    compute_fold_rgb_stats,
    get_eval_transforms,
    get_tta_views,
    get_train_transforms,
)


def test_gamma_stretch_preserves_rgb_ratios_and_clamps() -> None:
    """Verify luminance-preserving GammaStretch preserves RGB ratios, clamps, and guards zeros."""
    x = torch.tensor(
        [
            [[0.8, 0.0], [0.4, 0.2]],
            [[0.4, 0.0], [0.2, 0.2]],
            [[0.2, 0.0], [0.1, 0.2]],
        ],
        dtype=torch.float32,
    )
    tv_x = tv_tensors.Image(x)

    bright = GammaStretch(gamma=0.5)(tv_x)
    assert isinstance(bright, tv_tensors.Image)
    assert torch.isfinite(bright).all()
    assert float(bright.min()) >= 0.0 and float(bright.max()) <= 1.0
    # Pure black pixel maps cleanly to 0 without NaNs
    assert torch.allclose(bright[:, 0, 1], torch.zeros(3))
    # Brightened pixel with overshoot (0.8 * 0.467^-0.5 > 1.0) is clamped at 1.0
    assert float(bright[0, 0, 0]) == pytest.approx(1.0)
    # Unsaturated pixel keeps exact R:G:B ratio (0.4:0.2:0.1 == 4:2:1)
    assert float(bright[0, 1, 0] / bright[1, 1, 0]) == pytest.approx(2.0, rel=1e-4)
    assert float(bright[1, 1, 0] / bright[2, 1, 0]) == pytest.approx(2.0, rel=1e-4)

    dark = GammaStretch(gamma=1.25)(x)
    assert float(dark[0, 1, 0]) < float(x[0, 1, 0])
    assert float(dark[0, 1, 0] / dark[1, 1, 0]) == pytest.approx(2.0, rel=1e-4)

    ident = GammaStretch(gamma=1.0)(x)
    assert torch.allclose(ident, x)

    for bad in (0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            GammaStretch(gamma=bad)


@pytest.mark.parametrize("preset", ["none", "geometric", "photometric", "three_families", "all", ["geometric", "photometric"]])
@pytest.mark.parametrize("normalization", ["imagenet", "dataset"])
def test_train_and_eval_transforms_all_presets(
    preset: str | list[str],
    normalization: str,
) -> None:
    """Verify training and eval transforms emit finite float32 tensors across presets."""
    img = Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8), mode="RGB")
    mean = (0.2, 0.2, 0.2) if normalization == "dataset" else (0.485, 0.456, 0.406)
    std = (0.15, 0.15, 0.15) if normalization == "dataset" else (0.229, 0.224, 0.225)

    train_tf = get_train_transforms(
        image_size=64,
        mean=mean,
        std=std,
        preset=preset,
        normalization=normalization,
        gamma=0.85,
    )
    eval_tf = get_eval_transforms(image_size=64, mean=mean, std=std, gamma=0.85)

    out_train = train_tf(img)
    out_eval = eval_tf(img)
    assert out_train.shape == (3, 64, 64) and out_train.dtype == torch.float32
    assert out_eval.shape == (3, 64, 64) and out_eval.dtype == torch.float32
    assert torch.isfinite(out_train).all() and torch.isfinite(out_eval).all()


def test_random_rot90_and_tta_views() -> None:
    """Verify RandomRot90 preserves shape and get_tta_views yields exact symmetry counts."""
    x = torch.randn(2, 3, 16, 16)
    rotated = RandomRot90()(x)
    assert rotated.shape == x.shape

    expected_counts = {"none": 1, "mirror": 2, "flips": 4, "rot90": 4, "d4": 8}
    for mode, count in expected_counts.items():
        views = get_tta_views(x, mode=mode)
        assert len(views) == count
        assert all(v.shape == x.shape for v in views)


def test_star_image_dataset_and_stretched_fold_stats(tmp_path: Path) -> None:
    """Verify StarImageDataset tuple contracts and leak-free stretched RGB statistics."""
    train_dir = tmp_path / "train"
    train_dir.mkdir(parents=True)
    meta_dir = tmp_path / "metadata"
    meta_dir.mkdir(parents=True)

    rows = []
    for idx in range(4):
        img_id = f"train_{idx:05d}"
        arr = np.full((32, 32, 3), 40 + 30 * idx, dtype=np.uint8)
        Image.fromarray(arr, mode="RGB").save(train_dir / f"{img_id}.png")
        rows.append({"id": img_id, "label": idx % 2, "sample_weight": 0.5 if idx == 3 else 1.0})
    df = pd.DataFrame(rows)

    ds_basic = StarImageDataset(tmp_path, df, split="train", labeled=True)
    img0, lbl0 = ds_basic[0]
    assert img0.shape == (3, 32, 32) and int(lbl0) == 0

    ds_full = StarImageDataset(tmp_path, df, split="train", labeled=True, return_weight=True, return_id=True)
    img3, lbl3, w3, id3 = ds_full[3]
    assert img3.shape == (3, 32, 32) and int(lbl3) == 1
    assert float(w3) == pytest.approx(0.5) and id3 == "train_00003"

    ds_test = StarImageDataset(tmp_path, df[["id"]], split="train", labeled=False, return_id=True)
    t_img, t_id = ds_test[1]
    assert t_img.shape == (3, 32, 32) and t_id == "train_00001"

    mean_rgb, std_rgb = compute_fold_rgb_stats(meta_dir, df, data_dir=tmp_path, gamma=0.85)
    assert len(mean_rgb) == 3 and len(std_rgb) == 3
    assert all(0.0 < m < 1.0 for m in mean_rgb)
    assert all(s > 0.0 for s in std_rgb)
