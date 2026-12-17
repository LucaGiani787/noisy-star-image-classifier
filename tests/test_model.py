"""Synthetic unit tests for StarClassifier backbones, pooling, hypercolumns, and Grad-CAM."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from noisy_star_image_classifier.model import (
    SUPPORTED_BACKBONES,
    GeM2d,
    build_star_model,
    count_total_params,
    count_trainable_params,
    stage_layers,
)
from noisy_star_image_classifier.utils import default_gradcam_layers, grad_cam


@pytest.mark.parametrize("backbone", SUPPORTED_BACKBONES)
@pytest.mark.parametrize("pooling", ["gap", "gem"])
def test_build_backbones_gap_and_gem(backbone: str, pooling: str) -> None:
    """Verify all supported backbones build cleanly with GAP and learnable GeM pooling."""
    model = build_star_model(
        backbone_name=backbone,
        mode="from_scratch",
        num_classes=10,
        pooling=pooling,
        gem_p=3.0,
    )
    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()

    if pooling == "gap":
        assert model.pool is None
    else:
        assert isinstance(model.pool, GeM2d)
        layers = stage_layers(model)
        assert "Pooling (GeM)" in layers
        groups = model.parameter_groups(backbone_lr=1e-5, head_lr=1e-3)
        head_param_ids = {id(p) for p in groups[-1]["params"]}
        assert id(model.pool.p) in head_param_ids


@pytest.mark.parametrize("backbone", SUPPORTED_BACKBONES)
def test_hypercolumn_fusion_and_gradcam(backbone: str) -> None:
    """Verify multi-stage hypercolumn fusion forward pass and Grad-CAM compatibility."""
    model = build_star_model(
        backbone_name=backbone,
        mode="from_scratch",
        num_classes=10,
        pooling="gem",
        use_hypercolumn=True,
    ).eval()
    x = torch.randn(2, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (2, 10)
    assert torch.isfinite(logits).all()
    assert model.use_hypercolumn is True
    assert model.hypercolumn_stages is not None and len(model.hypercolumn_stages) == 3

    cam_layers = default_gradcam_layers(model)
    assert cam_layers
    target_layer = next(iter(cam_layers.values()))
    cams = grad_cam(model, x, target_layer, classes=torch.tensor([0, 1]))
    assert cams.shape == (2, 64, 64)
    assert torch.isfinite(cams).all()


def test_stage_freezing_and_batchnorm_eval() -> None:
    """Verify freezing stages reduces trainable params and keeps frozen BatchNorm2d in eval."""
    model = build_star_model(
        backbone_name="densenet161",
        mode="from_scratch",
        num_classes=10,
    )
    total = count_total_params(model)
    model.set_trainable_stages(0, freeze_batch_norm=True)
    trainable = count_trainable_params(model)
    assert 0 < trainable < total

    model.train()
    for module in model.backbone.features.modules():
        if isinstance(module, nn.BatchNorm2d):
            assert module.training is False
