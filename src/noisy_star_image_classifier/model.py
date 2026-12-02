"""General-purpose pre-trained CNN/ConvNeXt model wrappers and ensembling utilities.

Supported backbones (ImageNet-1K pre-trained via torchvision):
  - ``densenet161`` (12 feature stages)
  - ``efficientnet_v2_m`` (9 feature stages)
  - ``convnext_base`` (8 feature stages)

Competition rule reminder: general-purpose pre-trained models are permitted;
models designed or pre-trained specifically for space/astronomical imagery are
strictly prohibited.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable

import torch
import torchvision.models as tv_models
from torch import nn


@dataclass(frozen=True)
class _BackboneSpec:
    builder: Callable[..., nn.Module]
    weights: object
    num_stages: int
    has_batch_norm: bool


_BACKBONE_SPECS: dict[str, _BackboneSpec] = {
    "densenet161": _BackboneSpec(
        builder=tv_models.densenet161,
        weights=tv_models.DenseNet161_Weights.IMAGENET1K_V1,
        num_stages=12,
        has_batch_norm=True,
    ),
    "efficientnet_v2_m": _BackboneSpec(
        builder=tv_models.efficientnet_v2_m,
        weights=tv_models.EfficientNet_V2_M_Weights.IMAGENET1K_V1,
        num_stages=9,
        has_batch_norm=True,
    ),
    "convnext_base": _BackboneSpec(
        builder=tv_models.convnext_base,
        weights=tv_models.ConvNeXt_Base_Weights.IMAGENET1K_V1,
        num_stages=8,
        has_batch_norm=False,
    ),
}

SUPPORTED_BACKBONES: tuple[str, ...] = tuple(_BACKBONE_SPECS)
VALID_TRAINING_MODES: tuple[str, ...] = ("from_scratch", "transfer_learning", "fine_tuning")


def _replace_classifier_head(
    backbone_name: str,
    backbone: nn.Module,
    num_classes: int,
    dropout_rate: float,
) -> None:
    """Replace the ImageNet classification head with a `num_classes` head preserving architecture norms."""
    if backbone_name == "densenet161":
        in_features = backbone.classifier.in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )
        return

    if backbone_name == "efficientnet_v2_m":
        in_features = backbone.classifier[-1].in_features
        backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )
        return

    if backbone_name == "convnext_base":
        # Preserve ConvNeXt's LayerNorm2d and Flatten layers ahead of Dropout + Linear
        norm_layer = backbone.classifier[0]
        flatten_layer = backbone.classifier[1]
        in_features = backbone.classifier[-1].in_features
        backbone.classifier = nn.Sequential(
            norm_layer,
            flatten_layer,
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )
        return

    raise ValueError(
        f"Unknown backbone {backbone_name!r}. Valid choices: {list(SUPPORTED_BACKBONES)}."
    )


class StarClassifier(nn.Module):
    """General-purpose image classifier with stage-level and BatchNorm freezing.

    Args:
        backbone_name: One of ``'densenet161'``, ``'efficientnet_v2_m'``, or ``'convnext_base'``.
        num_classes: Number of target classes (10 for this task).
        pretrained: If True, initialize with general-purpose ImageNet-1K weights.
        trainable_stages: Number of trailing feature stages to keep trainable.
            - ``None`` or ``>= num_stages``: all feature stages and classifier train.
            - ``0``: freeze all feature stages; train only the classifier head (transfer learning).
            - ``k`` (``0 < k < num_stages``): freeze the first ``num_stages - k`` stages and
              unfreeze the last ``k`` stages plus the classifier head (fine-tuning).
        dropout_rate: Dropout probability applied ahead of the final linear layer.
        freeze_batch_norm: If True, keep all ``nn.BatchNorm2d`` layers in ``.eval()`` mode
            even when ``model.train(True)`` is called (recommended during fine-tuning).
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_v2_m",
        num_classes: int = 10,
        pretrained: bool = True,
        trainable_stages: int | None = None,
        dropout_rate: float = 0.1,
        freeze_batch_norm: bool = False,
    ) -> None:
        super().__init__()
        if backbone_name not in _BACKBONE_SPECS:
            raise ValueError(
                f"Unknown backbone {backbone_name!r}. Valid choices: {list(SUPPORTED_BACKBONES)}."
            )
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError(f"dropout_rate must be in [0.0, 1.0); got {dropout_rate}.")

        spec = _BACKBONE_SPECS[backbone_name]
        weights = spec.weights if pretrained else None

        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.dropout_rate = dropout_rate
        self.freeze_batch_norm = freeze_batch_norm
        self.trainable_stages: int | None = trainable_stages
        self.frozen: list[nn.Module] = []

        self.backbone = spec.builder(weights=weights, progress=False)
        _replace_classifier_head(backbone_name, self.backbone, num_classes, dropout_rate)
        self.set_trainable_stages(trainable_stages, freeze_batch_norm=freeze_batch_norm)

    @property
    def num_stages(self) -> int:
        """Total number of sequential feature stages in ``self.backbone.features``."""
        return len(self.backbone.features)

    def set_trainable_stages(
        self,
        trainable_stages: int | None,
        freeze_batch_norm: bool | None = None,
    ) -> None:
        """Freeze all feature stages except the last ``trainable_stages`` (None trains all)."""
        if trainable_stages is not None and trainable_stages < 0:
            raise ValueError(
                f"trainable_stages must be None or a non-negative integer; got {trainable_stages}."
            )

        # Reset every parameter to trainable before applying the requested stage freeze
        self.backbone.requires_grad_(True)
        stages = list(self.backbone.features.children())

        if trainable_stages is None or trainable_stages >= len(stages):
            self.frozen = []
        else:
            n_frozen = len(stages) - trainable_stages
            self.frozen = stages[:n_frozen]
            for stage in self.frozen:
                stage.requires_grad_(False)

        self.trainable_stages = trainable_stages
        if freeze_batch_norm is not None:
            self.freeze_batch_norm = bool(freeze_batch_norm)

        # Apply eval mode immediately to frozen stages and BatchNorm layers if requested
        self.train(self.training)

    def train(self, mode: bool = True) -> StarClassifier:
        """Switch training mode while keeping frozen stages (and optional BatchNorms) in eval mode."""
        super().train(mode)
        for stage in self.frozen:
            stage.eval()
        if self.freeze_batch_norm:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Return the list of parameters that currently require gradients."""
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float | None = None,
    ) -> list[dict]:
        """Build optimizer parameter groups with optional differential learning rates."""
        if head_lr is None or head_lr == backbone_lr:
            params = self.trainable_parameters()
            return [{"params": params, "lr": backbone_lr}] if params else []

        backbone_params = [p for p in self.backbone.features.parameters() if p.requires_grad]
        head_params = [p for p in self.backbone.classifier.parameters() if p.requires_grad]

        groups: list[dict] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr})
        return groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


def build_star_model(
    backbone_name: str = "efficientnet_v2_m",
    mode: str = "transfer_learning",
    num_classes: int = 10,
    dropout_rate: float = 0.1,
    fine_tuned_stages: int | None = None,
    freeze_batch_norm: bool = True,
    init_state_dict: Mapping[str, torch.Tensor] | None = None,
) -> StarClassifier:
    """Construct a ``StarClassifier`` configured for one of the three training modes.

    Modes:
      - ``'from_scratch'``: random initialization, all stages trainable, BatchNorm active.
      - ``'transfer_learning'``: ImageNet-1K backbone frozen (``trainable_stages=0``),
        only the classifier head trains.
      - ``'fine_tuning'``: unfreezes the last ``fine_tuned_stages`` stages (``None`` trains
        all stages) with ``freeze_batch_norm=True`` by default; pass ``init_state_dict``
        from the transfer-learning model to warm-start fine-tuning cleanly.
    """
    if mode not in VALID_TRAINING_MODES:
        raise ValueError(
            f"Unknown training mode {mode!r}. Valid choices: {list(VALID_TRAINING_MODES)}."
        )

    if mode == "from_scratch":
        model = StarClassifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=False,
            trainable_stages=None,
            dropout_rate=dropout_rate,
            freeze_batch_norm=False,
        )
    elif mode == "transfer_learning":
        model = StarClassifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=(init_state_dict is None),
            trainable_stages=0,
            dropout_rate=dropout_rate,
            freeze_batch_norm=False,
        )
    else:  # fine_tuning
        model = StarClassifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=(init_state_dict is None),
            trainable_stages=fine_tuned_stages,
            dropout_rate=dropout_rate,
            freeze_batch_norm=freeze_batch_norm,
        )

    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)
    return model


def stage_layers(model: StarClassifier) -> dict[str, nn.Module]:
    """Return an ordered mapping of backbone stages and classifier for gradient inspection."""
    layers: dict[str, nn.Module] = {}
    for idx, (child_name, module) in enumerate(model.backbone.features.named_children()):
        label = f"Stage {idx}" if child_name.isdigit() else f"Stage {idx} ({child_name})"
        layers[label] = module
    layers["Classifier"] = model.backbone.classifier
    return layers


def count_trainable_params(model: nn.Module) -> int:
    """Return the number of parameters that currently receive gradients."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model: nn.Module) -> int:
    """Return the total number of parameters in ``model``."""
    return sum(p.numel() for p in model.parameters())


class Ensemble(nn.Module):
    """Probability- or logit-averaging ensemble over multiple trained models or folds."""

    def __init__(
        self,
        members: Sequence[nn.Module],
        weights: Sequence[float] | None = None,
        mode: str = "probs",
    ) -> None:
        super().__init__()
        if not members:
            raise ValueError("Ensemble requires at least one member model.")
        if mode not in {"probs", "logits"}:
            raise ValueError(f"Unknown ensemble mode {mode!r}. Valid choices: ['logits', 'probs'].")

        self.members = nn.ModuleList(members)
        self.mode = mode

        if weights is None:
            norm_weights = [1.0 / len(members)] * len(members)
        else:
            if len(weights) != len(members):
                raise ValueError(
                    f"Length of weights ({len(weights)}) must match number of members ({len(members)})."
                )
            total = float(sum(weights))
            if total <= 0.0:
                raise ValueError("Sum of ensemble weights must be strictly positive.")
            norm_weights = [float(w) / total for w in weights]
        self.weights: tuple[float, ...] = tuple(norm_weights)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        combined: torch.Tensor | None = None
        for member, weight in zip(self.members, self.weights):
            logits = member(x).float()
            out = torch.softmax(logits, dim=1) if self.mode == "probs" else logits
            combined = out * weight if combined is None else combined + out * weight
        assert combined is not None
        return combined

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return class probabilities regardless of whether ``mode`` averages probs or logits."""
        out = self.forward(x)
        return out if self.mode == "probs" else torch.softmax(out, dim=1)
