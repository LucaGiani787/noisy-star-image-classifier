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

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn.functional as F
import torchvision.models as tv_models
from torch import nn


@dataclass(frozen=True)
class _BackboneSpec:
    """Static architecture metadata for a supported torchvision vision backbone."""

    builder: Callable[..., nn.Module]
    weights: object
    num_stages: int
    has_batch_norm: bool
    stage_channels: tuple[int, ...]
    default_hypercolumn_stages: tuple[int, ...]


_BACKBONE_SPECS: dict[str, _BackboneSpec] = {
    "densenet161": _BackboneSpec(
        builder=tv_models.densenet161,
        weights=tv_models.DenseNet161_Weights.IMAGENET1K_V1,
        num_stages=12,
        has_batch_norm=True,
        stage_channels=(96, 96, 96, 96, 384, 192, 768, 384, 2112, 1056, 2208, 2208),
        default_hypercolumn_stages=(6, 8, 11),
    ),
    "efficientnet_v2_m": _BackboneSpec(
        builder=tv_models.efficientnet_v2_m,
        weights=tv_models.EfficientNet_V2_M_Weights.IMAGENET1K_V1,
        num_stages=9,
        has_batch_norm=True,
        stage_channels=(24, 24, 48, 80, 160, 176, 304, 512, 1280),
        default_hypercolumn_stages=(3, 5, 8),
    ),
    "convnext_base": _BackboneSpec(
        builder=tv_models.convnext_base,
        weights=tv_models.ConvNeXt_Base_Weights.IMAGENET1K_V1,
        num_stages=8,
        has_batch_norm=False,
        stage_channels=(128, 128, 256, 256, 512, 512, 1024, 1024),
        default_hypercolumn_stages=(3, 5, 7),
    ),
}

SUPPORTED_BACKBONES: tuple[str, ...] = tuple(_BACKBONE_SPECS)
VALID_TRAINING_MODES: tuple[str, ...] = ("from_scratch", "transfer_learning", "fine_tuning")
VALID_POOLINGS: tuple[str, ...] = ("gap", "gem")


class GeM2d(nn.Module):
    """Generalized Mean (GeM) spatial pooling layer with optional learnable exponent ``p``.

    Computes ``(mean(clamp(x, min=eps) ** p)) ** (1 / p)`` in ``float32`` (AMP-safe)
    over the spatial dimensions ``(H, W)``, preserving a ``(B, C, 1, 1)`` output shape.
    Setting ``p = 1.0`` recovers standard Global Average Pooling on non-negative feature
    maps, while larger ``p`` values concentrate pooling on high-activation object regions
    rather than dark sky background.
    """

    def __init__(
        self,
        p: float = 3.0,
        eps: float = 1e-6,
        learnable: bool = True,
    ) -> None:
        """Initialize the Generalized Mean pooling layer.

        Args:
            p: Initial pooling exponent (finite float ``>= 1.0``; default ``3.0``).
            eps: Small positive floor preventing zero-base gradient instability.
            learnable: If True, register ``p`` as a trainable ``nn.Parameter``;
                otherwise store ``p`` as a fixed buffer.

        Raises:
            ValueError: If ``p`` is non-finite or ``< 1.0``, or if ``eps <= 0.0``.
        """
        super().__init__()
        if not math.isfinite(p) or p < 1.0:
            raise ValueError(f"GeM exponent p must be finite and >= 1.0; got {p!r}.")
        if not math.isfinite(eps) or eps <= 0.0:
            raise ValueError(f"GeM eps must be finite and > 0.0; got {eps!r}.")
        self.eps = float(eps)
        self.learnable = bool(learnable)
        init_tensor = torch.ones(1, dtype=torch.float32) * float(p)
        if self.learnable:
            self.p: nn.Parameter | torch.Tensor = nn.Parameter(init_tensor)
        else:
            self.register_buffer("p", init_tensor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply AMP-safe Generalized Mean pooling over spatial height and width.

        Args:
            x: 4D feature map tensor of shape ``(B, C, H, W)``.

        Returns:
            Pooled 4D tensor of shape ``(B, C, 1, 1)`` with the same dtype as ``x``.
        """
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            p_clamped = self.p.float().clamp(min=1.0)
            pooled = (
                x.float()
                .clamp(min=self.eps)
                .pow(p_clamped)
                .mean(dim=(-2, -1), keepdim=True)
                .pow(1.0 / p_clamped)
            )
        return pooled.to(dtype=x.dtype)


def _resolve_hypercolumn_stages(
    backbone_name: str,
    hypercolumn_stages: Sequence[int] | None,
) -> tuple[int, ...]:
    """Validate and resolve backbone stage indices used for hypercolumn fusion.

    Args:
        backbone_name: Registered backbone identifier from ``SUPPORTED_BACKBONES``.
        hypercolumn_stages: Optional sequence of distinct stage indices in
            ``[0, num_stages)``; defaults to the backbone's 3-scale semantic tuple.

    Returns:
        Sorted tuple of at least two unique integer stage indices.

    Raises:
        ValueError: If fewer than two stages are supplied, duplicates exist, or
            any stage index is out of range for ``backbone_name``.
    """
    spec = _BACKBONE_SPECS[backbone_name]
    if hypercolumn_stages is None:
        return spec.default_hypercolumn_stages
    stages = [int(s) for s in hypercolumn_stages]
    if len(stages) < 2:
        raise ValueError(
            f"hypercolumn_stages must specify at least 2 stages; got {stages}."
        )
    if len(set(stages)) != len(stages):
        raise ValueError(f"hypercolumn_stages must not contain duplicates; got {stages}.")
    invalid = [s for s in stages if s < 0 or s >= spec.num_stages]
    if invalid:
        raise ValueError(
            f"Invalid hypercolumn stage(s) {invalid} for {backbone_name!r} "
            f"(valid range: 0..{spec.num_stages - 1})."
        )
    return tuple(sorted(stages))


def _replace_classifier_head(
    backbone_name: str,
    backbone: nn.Module,
    num_classes: int,
    dropout_rate: float,
) -> None:
    """Replace the ImageNet classification head with a task-specific head.

    Preserves architecture-specific pooling/normalization layers ahead of the
    final linear projection (such as ConvNeXt's ``LayerNorm2d`` and ``Flatten``).

    Args:
        backbone_name: Registered backbone identifier from ``SUPPORTED_BACKBONES``.
        backbone: Instantiated ``torchvision`` backbone module modified in place.
        num_classes: Number of target output classes.
        dropout_rate: Dropout probability placed immediately before the linear layer.

    Returns:
        None. Modifies ``backbone.classifier`` in place.

    Raises:
        ValueError: If ``backbone_name`` is not in ``SUPPORTED_BACKBONES``.
    """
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
        pooling: Spatial pooling mode from ``VALID_POOLINGS`` (``'gap'`` default or ``'gem'``).
        gem_p: Initial GeM exponent ``p >= 1.0`` used when ``pooling='gem'``.
        use_hypercolumn: If True, pool and ``LayerNorm`` multiple semantic stages
            and concatenate them ahead of the classifier head.
        hypercolumn_stages: Optional stage indices fused when ``use_hypercolumn=True``
            (defaults to the backbone's 3-scale semantic stages).
    """

    def __init__(
        self,
        backbone_name: str = "efficientnet_v2_m",
        num_classes: int = 10,
        pretrained: bool = True,
        trainable_stages: int | None = None,
        dropout_rate: float = 0.1,
        freeze_batch_norm: bool = False,
        pooling: str = "gap",
        gem_p: float = 3.0,
        use_hypercolumn: bool = False,
        hypercolumn_stages: Sequence[int] | None = None,
    ) -> None:
        """Initialize the backbone, replace the classification head, and freeze requested stages.

        Args:
            backbone_name: Backbone architecture key from ``SUPPORTED_BACKBONES``.
            num_classes: Number of target classes for the classification head.
            pretrained: Whether to load general-purpose ImageNet-1K pretrained weights.
            trainable_stages: Trailing feature stages left trainable (``None`` for all,
                ``0`` for classifier head only).
            dropout_rate: Dropout probability in ``[0.0, 1.0)`` before the output linear layer.
            freeze_batch_norm: Whether to force all ``nn.BatchNorm2d`` layers to remain in
                evaluation mode during training.
            pooling: Spatial pooling mode (``'gap'`` or ``'gem'``).
            gem_p: Initial learnable exponent for ``GeM2d`` when ``pooling='gem'``.
            use_hypercolumn: Whether to enable multi-stage hypercolumn feature fusion.
            hypercolumn_stages: Optional sequence of stage indices to fuse when
                ``use_hypercolumn=True``; ignored when ``use_hypercolumn=False``.

        Raises:
            ValueError: If ``backbone_name``, ``dropout_rate``, ``pooling``, ``gem_p``,
                or ``hypercolumn_stages`` is invalid.
        """
        super().__init__()
        if backbone_name not in _BACKBONE_SPECS:
            raise ValueError(
                f"Unknown backbone {backbone_name!r}. Valid choices: {list(SUPPORTED_BACKBONES)}."
            )
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError(f"dropout_rate must be in [0.0, 1.0); got {dropout_rate}.")
        if pooling not in VALID_POOLINGS:
            raise ValueError(
                f"Unknown pooling {pooling!r}. Valid choices: {list(VALID_POOLINGS)}."
            )

        spec = _BACKBONE_SPECS[backbone_name]
        weights = spec.weights if pretrained else None

        self.backbone_name = backbone_name
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.dropout_rate = dropout_rate
        self.freeze_batch_norm = freeze_batch_norm
        self.pooling = pooling
        self.gem_p = float(gem_p)
        self.use_hypercolumn = bool(use_hypercolumn)
        self.hypercolumn_stages: tuple[int, ...] | None = (
            _resolve_hypercolumn_stages(backbone_name, hypercolumn_stages)
            if self.use_hypercolumn
            else None
        )
        self.trainable_stages: int | None = trainable_stages
        self.frozen: list[nn.Module] = []

        self.backbone = spec.builder(weights=weights, progress=False)
        if self.use_hypercolumn:
            assert self.hypercolumn_stages is not None
            fused_channels = [spec.stage_channels[idx] for idx in self.hypercolumn_stages]
            self.pool: GeM2d | None = None
            self.hypercolumn_pools: nn.ModuleList | None = nn.ModuleList(
                [
                    GeM2d(p=self.gem_p) if pooling == "gem" else nn.AdaptiveAvgPool2d(1)
                    for _ in fused_channels
                ]
            )
            self.hypercolumn_norms: nn.ModuleList | None = nn.ModuleList(
                [nn.LayerNorm(ch) for ch in fused_channels]
            )
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=dropout_rate),
                nn.Linear(sum(fused_channels), num_classes),
            )
        else:
            _replace_classifier_head(backbone_name, self.backbone, num_classes, dropout_rate)
            self.pool = GeM2d(p=self.gem_p) if pooling == "gem" else None
            self.hypercolumn_pools = None
            self.hypercolumn_norms = None

        self.set_trainable_stages(trainable_stages, freeze_batch_norm=freeze_batch_norm)

    @property
    def num_stages(self) -> int:
        """Return the number of sequential feature stages in the backbone.

        Returns:
            Integer count of child stages inside ``self.backbone.features``.
        """
        return len(self.backbone.features)

    def set_trainable_stages(
        self,
        trainable_stages: int | None,
        freeze_batch_norm: bool | None = None,
    ) -> None:
        """Freeze leading feature stages so only the last ``trainable_stages`` train.

        Resets all backbone parameters to trainable first, applies stage freezing
        (clamping safely when ``trainable_stages >= num_stages``), and immediately
        synchronizes ``.eval()`` states on frozen stages and BatchNorm layers.

        Args:
            trainable_stages: Number of trailing stages to train, ``0`` to freeze all
                feature stages, or ``None`` to train the entire backbone.
            freeze_batch_norm: Optional override for ``self.freeze_batch_norm``.

        Returns:
            None.

        Raises:
            ValueError: If ``trainable_stages`` is negative.
        """
        if trainable_stages is not None and trainable_stages < 0:
            raise ValueError(
                f"trainable_stages must be None or a non-negative integer; got {trainable_stages}."
            )

        # Reset every parameter to trainable before applying the requested stage freeze
        self.requires_grad_(True)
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
        """Set module training mode while keeping frozen stages and BatchNorms in eval mode.

        Args:
            mode: Desired training mode for unfrozen modules (``True`` for train,
                ``False`` for evaluation).

        Returns:
            This ``StarClassifier`` instance.
        """
        super().train(mode)
        for stage in self.frozen:
            stage.eval()
        if self.freeze_batch_norm:
            for module in self.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        return self

    def trainable_parameters(self) -> list[nn.Parameter]:
        """Collect all model parameters that currently require gradients.

        Returns:
            List of ``nn.Parameter`` objects with ``requires_grad == True``.
        """
        return [p for p in self.parameters() if p.requires_grad]

    def parameter_groups(
        self,
        backbone_lr: float,
        head_lr: float | None = None,
    ) -> list[dict]:
        """Build optimizer parameter groups with optional differential learning rates.

        Omits any group containing zero trainable parameters (for instance, the
        backbone group during linear-probe transfer learning).

        Args:
            backbone_lr: Learning rate assigned to trainable backbone feature stages
                (or to all trainable parameters when ``head_lr`` is omitted/equal).
            head_lr: Optional distinct learning rate for the classifier head.

        Returns:
            List of optimizer parameter-group dictionaries ``{'params': ..., 'lr': ...}``.
        """
        if head_lr is None or head_lr == backbone_lr:
            params = self.trainable_parameters()
            return [{"params": params, "lr": backbone_lr}] if params else []

        backbone_params = [p for p in self.backbone.features.parameters() if p.requires_grad]
        head_params = [p for p in self.backbone.classifier.parameters() if p.requires_grad]
        if self.pool is not None:
            head_params.extend(p for p in self.pool.parameters() if p.requires_grad)
        if self.hypercolumn_pools is not None:
            head_params.extend(p for p in self.hypercolumn_pools.parameters() if p.requires_grad)
        if self.hypercolumn_norms is not None:
            head_params.extend(p for p in self.hypercolumn_norms.parameters() if p.requires_grad)

        groups: list[dict] = []
        if backbone_params:
            groups.append({"params": backbone_params, "lr": backbone_lr})
        if head_params:
            groups.append({"params": head_params, "lr": head_lr})
        return groups

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw class logits for a batch of normalized RGB images.

        Args:
            x: Input image tensor of shape ``(B, 3, H, W)``.

        Returns:
            Logit tensor of shape ``(B, num_classes)``.
        """
        if self.use_hypercolumn:
            assert (
                self.hypercolumn_stages is not None
                and self.hypercolumn_pools is not None
                and self.hypercolumn_norms is not None
            )
            stage_to_slot = {stage_idx: slot for slot, stage_idx in enumerate(self.hypercolumn_stages)}
            max_stage = self.hypercolumn_stages[-1]
            last_stage_idx = self.num_stages - 1
            pooled_vectors: list[torch.Tensor] = []

            cur = x
            for idx, module in enumerate(self.backbone.features.children()):
                cur = module(cur)
                if idx in stage_to_slot:
                    slot = stage_to_slot[idx]
                    feat = (
                        F.relu(cur, inplace=False)
                        if self.backbone_name == "densenet161" and idx == last_stage_idx
                        else cur
                    )
                    vec = torch.flatten(self.hypercolumn_pools[slot](feat), 1)
                    pooled_vectors.append(self.hypercolumn_norms[slot](vec))
                if idx >= max_stage:
                    break

            fused = torch.cat(pooled_vectors, dim=1)
            return self.backbone.classifier(fused)

        if self.pool is None:
            return self.backbone(x)

        features = self.backbone.features(x)
        if self.backbone_name == "densenet161":
            features = F.relu(features, inplace=False)
        pooled = self.pool(features)
        if self.backbone_name == "convnext_base":
            return self.backbone.classifier(pooled)
        return self.backbone.classifier(torch.flatten(pooled, 1))


def build_star_model(
    backbone_name: str = "efficientnet_v2_m",
    mode: str = "transfer_learning",
    num_classes: int = 10,
    dropout_rate: float = 0.1,
    fine_tuned_stages: int | None = None,
    freeze_batch_norm: bool = True,
    init_state_dict: Mapping[str, torch.Tensor] | None = None,
    pooling: str = "gap",
    gem_p: float = 3.0,
    use_hypercolumn: bool = False,
    hypercolumn_stages: Sequence[int] | None = None,
) -> StarClassifier:
    """Construct a ``StarClassifier`` configured for one of the three training modes.

    Modes:
      - ``'from_scratch'``: random initialization, all stages trainable, BatchNorm active.
      - ``'transfer_learning'``: ImageNet-1K backbone frozen (``trainable_stages=0``),
        only the classifier head (and optional pooling/hypercolumn fusion layers) trains.
      - ``'fine_tuning'``: unfreezes the last ``fine_tuned_stages`` stages (``None`` trains
        all stages) with ``freeze_batch_norm=True`` by default; pass ``init_state_dict``
        from the transfer-learning model to warm-start fine-tuning cleanly.

    Args:
        backbone_name: Registered backbone identifier from ``SUPPORTED_BACKBONES``.
        mode: One of ``'from_scratch'``, ``'transfer_learning'``, or ``'fine_tuning'``.
        num_classes: Number of target output classes.
        dropout_rate: Dropout probability ahead of the linear classifier.
        fine_tuned_stages: Number of trailing stages unfrozen in ``'fine_tuning'``.
        freeze_batch_norm: Whether to freeze ``BatchNorm2d`` stats in ``'fine_tuning'``.
        init_state_dict: Optional weights dictionary loaded before returning the model.
        pooling: Spatial pooling strategy (``'gap'`` or ``'gem'``).
        gem_p: Initial exponent for ``GeM2d`` when ``pooling='gem'``.
        use_hypercolumn: Whether to enable multi-stage hypercolumn feature fusion.
        hypercolumn_stages: Optional stage indices fused when ``use_hypercolumn=True``.

    Returns:
        Configured ``StarClassifier`` instance.

    Raises:
        ValueError: If ``mode``, ``backbone_name``, ``pooling``, ``gem_p``, or
            ``hypercolumn_stages`` is invalid.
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
            pooling=pooling,
            gem_p=gem_p,
            use_hypercolumn=use_hypercolumn,
            hypercolumn_stages=hypercolumn_stages,
        )
    elif mode == "transfer_learning":
        model = StarClassifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=(init_state_dict is None),
            trainable_stages=0,
            dropout_rate=dropout_rate,
            freeze_batch_norm=False,
            pooling=pooling,
            gem_p=gem_p,
            use_hypercolumn=use_hypercolumn,
            hypercolumn_stages=hypercolumn_stages,
        )
    else:  # fine_tuning
        model = StarClassifier(
            backbone_name=backbone_name,
            num_classes=num_classes,
            pretrained=(init_state_dict is None),
            trainable_stages=fine_tuned_stages,
            dropout_rate=dropout_rate,
            freeze_batch_norm=freeze_batch_norm,
            pooling=pooling,
            gem_p=gem_p,
            use_hypercolumn=use_hypercolumn,
            hypercolumn_stages=hypercolumn_stages,
        )

    if init_state_dict is not None:
        model.load_state_dict(init_state_dict)
    return model


def stage_layers(model: StarClassifier) -> dict[str, nn.Module]:
    """Return an ordered mapping of backbone stages and classifier for gradient inspection.

    Args:
        model: ``StarClassifier`` instance whose feature stages and head are inspected.

    Returns:
        Dictionary mapping human-readable stage labels (plus optional pooling,
        hypercolumn fusion norms, and ``'Classifier'``) to their ``nn.Module`` objects.
    """
    layers: dict[str, nn.Module] = {}
    for idx, (child_name, module) in enumerate(model.backbone.features.named_children()):
        label = f"Stage {idx}" if child_name.isdigit() else f"Stage {idx} ({child_name})"
        layers[label] = module
    if model.pool is not None:
        layers["Pooling (GeM)"] = model.pool
    if model.hypercolumn_pools is not None and model.pooling == "gem":
        layers["Hypercolumn Pooling (GeM)"] = model.hypercolumn_pools
    if model.hypercolumn_norms is not None:
        layers["Hypercolumn Norms"] = model.hypercolumn_norms
    layers["Classifier"] = model.backbone.classifier
    return layers


def count_trainable_params(model: nn.Module) -> int:
    """Count parameters that currently receive gradients during backpropagation.

    Args:
        model: PyTorch module to inspect.

    Returns:
        Total number of scalar elements across parameters with ``requires_grad == True``.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model: nn.Module) -> int:
    """Count all parameters (trainable and frozen) contained in a model.

    Args:
        model: PyTorch module to inspect.

    Returns:
        Total number of scalar parameter elements in ``model``.
    """
    return sum(p.numel() for p in model.parameters())


class Ensemble(nn.Module):
    """Probability- or logit-averaging ensemble over multiple trained models or folds."""

    def __init__(
        self,
        members: Sequence[nn.Module],
        weights: Sequence[float] | None = None,
        mode: str = "probs",
    ) -> None:
        """Initialize the ensemble with member models and optional normalized weights.

        Args:
            members: Non-empty sequence of trained PyTorch classification models.
            weights: Optional positive weights matching ``members``; defaults to equal
                averaging and is normalized to sum to ``1.0``.
            mode: Aggregation space, either ``'probs'`` (average softmax probabilities)
                or ``'logits'`` (average raw logits).

        Raises:
            ValueError: If ``members`` is empty, ``mode`` is invalid, or ``weights``
                length/sum is invalid.
        """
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
        """Compute weighted ensemble predictions in probability or logit space.

        Args:
            x: Input batch tensor of shape ``(B, 3, H, W)``.

        Returns:
            Aggregated float32 tensor of shape ``(B, C)`` representing class
            probabilities (when ``mode='probs'``) or logits (when ``mode='logits'``).
        """
        combined: torch.Tensor | None = None
        for member, weight in zip(self.members, self.weights):
            logits = member(x).float()
            out = torch.softmax(logits, dim=1) if self.mode == "probs" else logits
            combined = out * weight if combined is None else combined + out * weight
        assert combined is not None
        return combined

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return calibrated class probabilities regardless of aggregation mode.

        Args:
            x: Input batch tensor of shape ``(B, 3, H, W)``.

        Returns:
            Float32 probability tensor of shape ``(B, C)`` summing to ``1.0`` per row.
        """
        out = self.forward(x)
        return out if self.mode == "probs" else torch.softmax(out, dim=1)
