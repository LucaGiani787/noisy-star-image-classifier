"""Synthetic unit tests for dataset transforms, TTA views, and lazy disk loading."""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image
from torchvision import tv_tensors

from noisy_star_image_classifier.dataset import (
    GammaStretch,
    LogPolarTransform,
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

    lp_mean, lp_std = compute_fold_rgb_stats(meta_dir, df, data_dir=tmp_path, log_polar=True)
    assert len(lp_mean) == 3 and len(lp_std) == 3
    assert all(0.0 < m < 1.0 for m in lp_mean)
    assert all(s > 0.0 for s in lp_std)


def test_log_polar_transform_geometry_equivariance_and_pickle() -> None:
    """Verify LogPolarTransform preserves shape/wrapper, maps rotations to angular rolls, and pickles cleanly."""
    lp = LogPolarTransform(min_radius=1.0)
    # Build a synthetic Cartesian image with a bright radial spoke along +x (theta = 0)
    h = w = 64
    y_coords, x_coords = torch.meshgrid(
        torch.arange(h, dtype=torch.float32) - (h - 1) / 2.0,
        torch.arange(w, dtype=torch.float32) - (w - 1) / 2.0,
        indexing="ij",
    )
    angle = torch.atan2(y_coords, x_coords)
    radius = torch.sqrt(x_coords**2 + y_coords**2)
    # Smooth azimuthal pattern cos(angle) * exp(-radius / 20)
    pattern = (0.5 + 0.4 * torch.cos(angle)) * torch.exp(-radius / 20.0)
    img = pattern.unsqueeze(0).repeat(3, 1, 1)
    tv_img = tv_tensors.Image(img)

    warped = lp(tv_img)
    assert isinstance(warped, tv_tensors.Image)
    assert warped.shape == (3, h, w) and warped.dtype == torch.float32
    assert torch.isfinite(warped).all()

    # Exact 90-degree rotation equivariance:
    # torch.rot90(k=1, dims=(-2, -1)) rotates CCW in image coordinates, so sampling
    # rot_cart at theta reads img at (theta + pi/2), matching torch.roll(shifts=-H//4).
    rot_cart = torch.rot90(img, k=1, dims=(-2, -1))
    warped_rot = lp(rot_cart)
    rolled = torch.roll(warped.as_subclass(torch.Tensor), shifts=-(h // 4), dims=-2)
    assert torch.allclose(warped_rot, rolled, atol=1e-5)

    # Pickle round-trip (required for Windows DataLoader spawn workers)
    restored = pickle.loads(pickle.dumps(lp))
    assert restored._grid_cache == {}
    assert torch.allclose(restored(img), warped.as_subclass(torch.Tensor), atol=1e-6)

    # Invalid constructor parameters raise ValueError
    with pytest.raises(ValueError):
        LogPolarTransform(min_radius=0.0)
    with pytest.raises(ValueError):
        LogPolarTransform(min_radius=5.0, max_radius=5.0)


def test_log_polar_transforms_and_tta_views() -> None:
    """Verify log-polar transforms keep galaxies centered and exact log-polar D4 TTA preserves radial axis."""
    from torchvision.transforms import v2 as transforms

    img = Image.fromarray(np.full((64, 64, 3), 100, dtype=np.uint8), mode="RGB")
    cart_tf = get_train_transforms(image_size=64, preset="geometric", normalization="imagenet", log_polar=False)
    train_tf = get_train_transforms(image_size=64, preset="all", normalization="imagenet", log_polar=True)
    override_tf = get_train_transforms(
        image_size=64, preset="geometric", normalization="imagenet", log_polar=True, translate=(0.02, 0.02)
    )
    eval_tf = get_eval_transforms(image_size=64, log_polar=True)

    # Verify default translate="auto": (0.1, 0.1) for Cartesian, None (zero center shift) for Log-Polar
    cart_affines = [op for op in cart_tf.transforms if isinstance(op, transforms.RandomAffine)]
    lp_affines = [op for op in train_tf.transforms if isinstance(op, transforms.RandomAffine)]
    ov_affines = [op for op in override_tf.transforms if isinstance(op, transforms.RandomAffine)]
    assert len(cart_affines) == 1 and cart_affines[0].translate == (0.1, 0.1)
    assert len(lp_affines) == 1 and lp_affines[0].translate is None
    assert len(ov_affines) == 1 and ov_affines[0].translate == (0.02, 0.02)

    t_out = train_tf(img)
    e_out = eval_tf(img)
    assert t_out.shape == (3, 64, 64) and torch.isfinite(t_out).all()
    assert e_out.shape == (3, 64, 64) and torch.isfinite(e_out).all()

    # Build tensor varying strictly along radial axis (dim=-1): log-polar TTA must NEVER transpose it
    radial_grad = torch.linspace(0.0, 1.0, 16).view(1, 1, 1, 16).expand(2, 3, 16, 16).clone()
    expected_counts = {"none": 1, "mirror": 2, "flips": 4, "rot90": 4, "d4": 8}
    for mode, count in expected_counts.items():
        views = get_tta_views(radial_grad, mode=mode, log_polar=True)
        assert len(views) == count
        for view in views:
            assert view.shape == radial_grad.shape
            # Purely radial signal is strictly invariant under all rotations and flips!
            assert torch.allclose(view, radial_grad, atol=1e-6)
