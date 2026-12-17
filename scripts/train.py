"""Configurable CV training CLI for DenseNet161, EfficientNetV2-M, and ConvNeXt-Base.

Supports all three training regimes per backbone:
  - ``from_scratch``: random initialization, full network trainable.
  - ``transfer_learning``: ImageNet-1K frozen backbone, trainable classifier head.
  - ``fine_tuning``: warm-started from transfer learning (or ``--init-checkpoint``),
    unfreezing the last ``--fine-tuned-stages`` stages with frozen BatchNorms by default.
  - ``all``: runs all three modes per fold and saves side-by-side comparison artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from noisy_star_image_classifier.dataset import (
    VALID_NORMALIZATIONS,
    VALID_TRAIN_ONLY_ISSUES,
    VALID_TTA_MODES,
    create_fold_dataloaders,
)
from noisy_star_image_classifier.model import (
    SUPPORTED_BACKBONES,
    VALID_POOLINGS,
    StarClassifier,
    build_star_model,
    count_total_params,
    count_trainable_params,
)
from noisy_star_image_classifier.utils import (
    VALID_METRICS,
    append_experiment_log,
    apply_plot_style,
    collect_run_metadata,
    compare_experiments,
    compute_classification_metrics,
    compute_score,
    fit,
    format_folds_tag,
    get_device,
    load_checkpoint,
    plot_experiment_comparison,
    plot_history,
    predict_proba,
    print_classification_metrics,
    save_checkpoint,
    set_seed,
    to_json_safe,
    top_confusion_pairs,
)

CLI_MODES: tuple[str, ...] = ("from_scratch", "transfer_learning", "fine_tuning", "all")
MODE_DISPLAY_NAMES: dict[str, str] = {
    "from_scratch": "From scratch",
    "transfer_learning": "Transfer learning",
    "fine_tuning": "Fine-tuning",
}


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line argument parser for CV training runs.

    Configures path overrides, backbone and training-regime choices,
    optimizer/scheduler/early-stopping hyperparameters, dataset/augmentation
    controls, and dry-run utilities.

    Returns:
        Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        description="Train and evaluate noisy-star image classifiers across CV folds."
    )

    # Paths & experiment naming
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--metadata-dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument(
        "--run-name",
        type=str,
        default=None,
        help="Optional run folder name under models/<backbone>/ (default: <folds>_<mode>_<timestamp>).",
    )
    parser.add_argument(
        "--experiment-log",
        type=Path,
        default=None,
        help="Optional JSONL ledger path (default: models/<backbone>/experiments.jsonl).",
    )

    # Architecture & training regime
    parser.add_argument(
        "--backbone",
        type=str,
        choices=SUPPORTED_BACKBONES,
        default="efficientnet_v2_m",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=CLI_MODES,
        default="fine_tuning",
        help="Training regime: from_scratch, transfer_learning, fine_tuning (TL->FT), or all.",
    )
    parser.add_argument("--num-classes", type=int, default=10)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--pooling",
        type=str,
        choices=VALID_POOLINGS,
        default="gap",
        help="Spatial pooling layer before the classifier head: 'gap' (default) or learnable 'gem'.",
    )
    parser.add_argument(
        "--gem-p",
        type=float,
        default=3.0,
        help="Initial learnable GeM pooling exponent (>= 1.0) when --pooling gem is enabled.",
    )
    parser.add_argument(
        "--hypercolumn",
        action="store_true",
        help="Enable multi-stage hypercolumn feature fusion across semantic backbone scales.",
    )
    parser.add_argument(
        "--hypercolumn-stages",
        type=int,
        nargs="+",
        default=None,
        help="Optional explicit stage indices fused when --hypercolumn is enabled (default: last 3 scales).",
    )
    parser.add_argument(
        "--fine-tuned-stages",
        type=int,
        default=None,
        help="Number of trailing backbone stages unfrozen during fine-tuning (default: all stages).",
    )
    parser.add_argument(
        "--no-freeze-bn",
        action="store_true",
        help="Keep BatchNorm2d layers in train mode during fine-tuning (frozen by default).",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Optional transfer-learning checkpoint to warm-start single-fold --mode fine_tuning.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Skip ImageNet-1K weight downloads (useful for offline CPU dry runs).",
    )

    # Optimization & early stopping
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--ft-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--ft-lr", type=float, default=1e-5)
    parser.add_argument(
        "--backbone-lr-factor",
        type=float,
        default=1.0,
        help="Multiplier applied to --ft-lr for backbone stages during fine-tuning (1.0 = uniform LR).",
    )
    parser.add_argument("--optimizer", type=str, choices=("adamw", "adam"), default="adamw")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=("cosine", "plateau", "none"),
        default="cosine",
    )
    parser.add_argument("--max-grad-norm", type=float, default=None)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--metric", type=str, choices=VALID_METRICS, default="weighted_f1")
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--label-smoothing", type=float, default=0.0)

    # Data, folds, and TTA
    parser.add_argument("--folds", type=int, nargs="+", default=[0])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument(
        "--augmentation",
        type=str,
        nargs="+",
        default=["geometric"],
        help="Preset shortcut (none/three_families/all) or atomic families (geometric photometric erasing cutouts).",
    )
    parser.add_argument(
        "--normalization",
        type=str,
        choices=sorted(VALID_NORMALIZATIONS),
        default="imagenet",
    )
    parser.add_argument(
        "--gamma",
        type=float,
        default=None,
        help=(
            "Optional luminance-preserving gamma stretch exponent (> 0, off by default; "
            "avoid aggressive values — keep mild e.g. 0.75-0.90 or 1.10-1.25)."
        ),
    )
    parser.add_argument(
        "--log-polar",
        action="store_true",
        help="Transform input images into centered (angle, log-radius) log-polar coordinates to linearize spiral arms.",
    )
    parser.add_argument(
        "--exclude-issues",
        type=str,
        nargs="*",
        choices=sorted(VALID_TRAIN_ONLY_ISSUES),
        default=None,
        help="Optional quality issues excluded from the training split only.",
    )
    parser.add_argument(
        "--exclude-val-issues",
        type=str,
        nargs="*",
        choices=sorted(VALID_TRAIN_ONLY_ISSUES),
        default=None,
        help="Optional quality issues excluded from the validation split using training-fold thresholds.",
    )
    parser.add_argument(
        "--pseudo-labels",
        type=Path,
        default=None,
        help="Optional pseudo_labels.csv path merged strictly into training splits (off by default).",
    )
    parser.add_argument(
        "--pseudo-min-confidence",
        type=float,
        default=None,
        help="Optional runtime minimum confidence cutoff applied to --pseudo-labels.",
    )
    parser.add_argument(
        "--pseudo-max-per-class",
        type=int,
        default=None,
        help="Optional maximum pseudo-labeled samples retained per class.",
    )
    parser.add_argument(
        "--pseudo-weight",
        type=float,
        default=0.5,
        help="Relative loss weight assigned to pseudo-labeled samples vs. 1.0 for gold labels (default: 0.5).",
    )
    parser.add_argument(
        "--pseudo-confidence-weighting",
        action="store_true",
        help="Scale each pseudo-label sample weight by its teacher confidence score.",
    )
    parser.add_argument(
        "--tta-mode",
        type=str,
        choices=sorted(VALID_TTA_MODES),
        default="none",
        help="TTA mode applied during final OOF validation inference.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    # Runtime & dry-run helpers
    parser.add_argument("--verbose", type=int, default=1)
    parser.add_argument("--prefer-cpu", action="store_true")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Cap batches per epoch/inference for quick smoke tests.",
    )
    return parser


def _build_optimizer(
    model: StarClassifier,
    optimizer_name: str,
    lr: float,
    weight_decay: float,
    backbone_lr_factor: float = 1.0,
) -> torch.optim.Optimizer:
    """Create an Adam or AdamW optimizer over trainable model parameters.

    Args:
        model: ``StarClassifier`` whose trainable parameters will be optimized.
        optimizer_name: Optimizer family, either ``'adamw'`` or ``'adam'``.
        lr: Base learning rate (applied to the head and to the backbone when
            ``backbone_lr_factor == 1.0``).
        weight_decay: L2 / decoupled weight-decay coefficient.
        backbone_lr_factor: Multiplier applied to ``lr`` for backbone feature
            stages; ``1.0`` uses a uniform learning rate across all trainable layers.

    Returns:
        Instantiated PyTorch optimizer.
    """
    if backbone_lr_factor != 1.0:
        params = model.parameter_groups(backbone_lr=lr * backbone_lr_factor, head_lr=lr)
    else:
        params = model.trainable_parameters()

    if optimizer_name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)


def _build_scheduler(
    scheduler_name: str,
    optimizer: torch.optim.Optimizer,
    epochs: int,
) -> object | None:
    """Create the requested learning-rate scheduler for a training stage.

    Args:
        scheduler_name: One of ``'cosine'``, ``'plateau'``, or ``'none'``.
        optimizer: Optimizer instance to schedule.
        epochs: Total epochs planned for the stage (sets ``T_max`` for cosine decay).

    Returns:
        Instantiated learning-rate scheduler, or ``None`` when ``scheduler_name == 'none'``.

    Raises:
        ValueError: If ``scheduler_name`` is not recognized.
    """
    if scheduler_name == "none":
        return None
    if scheduler_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    if scheduler_name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=0.5,
            patience=5,
        )
    raise ValueError(f"Unknown scheduler {scheduler_name!r}.")


def _build_mode_model(
    args: argparse.Namespace,
    mode: str,
    init_state_dict: dict[str, torch.Tensor] | None = None,
) -> StarClassifier:
    """Instantiate a ``StarClassifier`` configured for the requested training regime.

    Honors ``args.no_pretrained`` during offline or CPU dry runs so weight
    downloads are skipped when no ``init_state_dict`` is supplied.

    Args:
        args: Parsed CLI namespace containing backbone and architecture hyperparameters.
        mode: One of ``'from_scratch'``, ``'transfer_learning'``, or ``'fine_tuning'``.
        init_state_dict: Optional checkpoint weights used to warm-start fine-tuning.

    Returns:
        Configured ``StarClassifier`` module ready to be moved to the target device.
    """
    freeze_bn = not args.no_freeze_bn
    if args.no_pretrained and init_state_dict is None:
        if mode == "from_scratch":
            return StarClassifier(
                backbone_name=args.backbone,
                num_classes=args.num_classes,
                pretrained=False,
                trainable_stages=None,
                dropout_rate=args.dropout,
                freeze_batch_norm=False,
                pooling=args.pooling,
                gem_p=args.gem_p,
                use_hypercolumn=args.hypercolumn,
                hypercolumn_stages=args.hypercolumn_stages,
            )
        if mode == "transfer_learning":
            return StarClassifier(
                backbone_name=args.backbone,
                num_classes=args.num_classes,
                pretrained=False,
                trainable_stages=0,
                dropout_rate=args.dropout,
                freeze_batch_norm=False,
                pooling=args.pooling,
                gem_p=args.gem_p,
                use_hypercolumn=args.hypercolumn,
                hypercolumn_stages=args.hypercolumn_stages,
            )
        return StarClassifier(
            backbone_name=args.backbone,
            num_classes=args.num_classes,
            pretrained=False,
            trainable_stages=args.fine_tuned_stages,
            dropout_rate=args.dropout,
            freeze_batch_norm=freeze_bn,
            pooling=args.pooling,
            gem_p=args.gem_p,
            use_hypercolumn=args.hypercolumn,
            hypercolumn_stages=args.hypercolumn_stages,
        )

    return build_star_model(
        backbone_name=args.backbone,
        mode=mode,
        num_classes=args.num_classes,
        dropout_rate=args.dropout,
        fine_tuned_stages=args.fine_tuned_stages,
        freeze_batch_norm=freeze_bn,
        init_state_dict=init_state_dict,
        pooling=args.pooling,
        gem_p=args.gem_p,
        use_hypercolumn=args.hypercolumn,
        hypercolumn_stages=args.hypercolumn_stages,
    )


def _build_checkpoint_config(
    args: argparse.Namespace,
    *,
    mode: str,
    fold: int,
    model: StarClassifier,
    split_info: dict,
    augmentation: str | list[str],
    include_tta: bool = False,
) -> dict[str, object]:
    """Assemble the complete model, data, and optimization config stored in a checkpoint.

    Args:
        args: Parsed CLI namespace containing architecture, data, and optimizer settings.
        mode: Training regime name (``'from_scratch'``, ``'transfer_learning'``,
            or ``'fine_tuning'``).
        fold: Zero-based CV fold index.
        model: Trained ``StarClassifier`` instance.
        split_info: Split metadata dictionary returned by ``create_fold_dataloaders()``.
        augmentation: Normalized augmentation preset string or family list.
        include_tta: Whether to include ``'tta_mode'`` (used for ``fold_{fold}_best.pt``).

    Returns:
        Self-describing hyperparameter dictionary saved under ``ckpt['config']``.
    """
    is_ft = mode == "fine_tuning"
    effective_epochs = (args.ft_epochs if args.ft_epochs is not None else args.epochs) if is_ft else args.epochs
    effective_lr = args.ft_lr if is_ft else args.lr
    effective_eval_bs = args.eval_batch_size if args.eval_batch_size is not None else args.batch_size
    cfg: dict[str, object] = {
        "backbone": args.backbone,
        "mode": mode,
        "fold": int(fold),
        "num_classes": int(args.num_classes),
        "pretrained": (not args.no_pretrained) if mode != "from_scratch" else False,
        "dropout": float(args.dropout),
        "pooling": args.pooling,
        "gem_p": float(args.gem_p) if args.pooling == "gem" else None,
        "use_hypercolumn": bool(model.use_hypercolumn),
        "hypercolumn_stages": (
            list(model.hypercolumn_stages) if model.hypercolumn_stages is not None else None
        ),
        "fine_tuned_stages": args.fine_tuned_stages,
        "freeze_batch_norm": (not args.no_freeze_bn) if is_ft else False,
        "image_size": int(args.image_size),
        "normalization": args.normalization,
        "gamma": split_info["gamma"],
        "log_polar": bool(split_info["log_polar"]),
        "mean": list(split_info["mean"]),
        "std": list(split_info["std"]),
        "exclude_issues": split_info["exclude_issues"],
        "exclude_val_issues": split_info["exclude_val_issues"],
        "pseudo_labels_path": split_info["pseudo_labels_path"],
        "pseudo_min_confidence": split_info["pseudo_min_confidence"],
        "pseudo_max_per_class": split_info["pseudo_max_per_class"],
        "pseudo_weight": split_info["pseudo_weight"],
        "pseudo_confidence_weighting": split_info["pseudo_confidence_weighting"],
        "n_gold_train": split_info["n_gold_train"],
        "n_pseudo_train": split_info["n_pseudo_train"],
        "augmentation": augmentation,
        "batch_size": int(args.batch_size),
        "eval_batch_size": int(effective_eval_bs),
        "optimizer": args.optimizer,
        "scheduler": args.scheduler,
        "epochs": int(effective_epochs),
        "base_epochs": int(args.epochs),
        "ft_epochs": int(args.ft_epochs) if args.ft_epochs is not None else None,
        "lr": float(effective_lr),
        "base_lr": float(args.lr),
        "ft_lr": float(args.ft_lr),
        "backbone_lr_factor": float(args.backbone_lr_factor if is_ft else 1.0),
        "weight_decay": float(args.weight_decay),
        "label_smoothing": float(args.label_smoothing),
        "use_class_weights": bool(args.use_class_weights),
        "patience": int(args.patience),
        "max_grad_norm": float(args.max_grad_norm) if args.max_grad_norm is not None else None,
        "metric": args.metric,
        "seed": int(args.seed),
    }
    if include_tta:
        cfg["tta_mode"] = args.tta_mode
    return cfg


def _modes_to_run(args: argparse.Namespace) -> list[str]:
    """Resolve the ordered sequence of training regimes to execute per fold.

    Expands ``'all'`` into all three regimes and prepends ``'transfer_learning'``
    ahead of ``'fine_tuning'`` when no ``--init-checkpoint`` is supplied.

    Args:
        args: Parsed CLI namespace containing ``mode`` and ``init_checkpoint``.

    Returns:
        Ordered list of regime names to execute.
    """
    if args.mode == "all":
        return ["from_scratch", "transfer_learning", "fine_tuning"]
    if args.mode == "fine_tuning" and args.init_checkpoint is None:
        return ["transfer_learning", "fine_tuning"]
    return [args.mode]


def train_fold(
    fold: int,
    args: argparse.Namespace,
    metadata_dir: Path,
    run_dir: Path,
    device: torch.device,
    run_metadata: dict[str, object] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Train requested regime(s) on a single CV fold and export fold artifacts.

    Saves per-mode checkpoints, histories, learning curves, optional multi-mode
    comparison tables/plots, the winning ``fold_{fold}_best.pt`` checkpoint, and
    returns out-of-fold validation probabilities (with optional TTA).

    Args:
        fold: Zero-based cross-validation fold index.
        args: Parsed CLI hyperparameters and runtime configuration.
        metadata_dir: Directory containing ``folds.csv`` and metadata CSVs.
        run_dir: Output directory where checkpoints, plots, and logs are saved.
        device: Target PyTorch compute device.
        run_metadata: Optional provenance metadata dictionary embedded in checkpoints.

    Returns:
        Tuple ``(fold_summary, oof_df)`` containing per-fold metrics/metadata and
        the out-of-fold validation predictions DataFrame.
    """
    augmentation: str | list[str] = (
        args.augmentation[0] if len(args.augmentation) == 1 else list(args.augmentation)
    )
    train_loader, val_loader, split_info = create_fold_dataloaders(
        data_dir=args.data_dir,
        metadata_dir=metadata_dir,
        fold=fold,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        image_size=args.image_size,
        augmentation=augmentation,
        exclude_issues=args.exclude_issues,
        exclude_val_issues=args.exclude_val_issues,
        pseudo_labels_path=args.pseudo_labels,
        pseudo_min_confidence=args.pseudo_min_confidence,
        pseudo_max_per_class=args.pseudo_max_per_class,
        pseudo_weight=args.pseudo_weight,
        pseudo_confidence_weighting=args.pseudo_confidence_weighting,
        normalization=args.normalization,
        gamma=args.gamma,
        log_polar=args.log_polar,
        num_classes=args.num_classes,
        num_workers=args.num_workers,
        val_return_id=True,
        seed=args.seed,
    )
    if split_info["n_pseudo_train"] > 0:
        print(
            f"Fold {fold} training set: {split_info['n_gold_train']} gold + "
            f"{split_info['n_pseudo_train']} pseudo = {split_info['n_train']} images "
            f"(val={split_info['n_val']} | pseudo_weight={split_info['pseudo_weight']}, "
            f"conf_weighted={split_info['pseudo_confidence_weighting']})"
        )

    weight_tensor = split_info["class_weights"].to(device) if args.use_class_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor, label_smoothing=args.label_smoothing)

    modes = _modes_to_run(args)
    trained_models: dict[str, StarClassifier] = {}
    histories: dict[str, dict] = {}
    mode_summaries: dict[str, dict] = {}
    tl_state_dict: dict[str, torch.Tensor] | None = None

    if args.init_checkpoint is not None:
        tl_state_dict = load_checkpoint(args.init_checkpoint, device="cpu")["state_dict"]

    for mode in modes:
        display_name = MODE_DISPLAY_NAMES[mode]
        set_seed(args.seed + fold)

        init_state = tl_state_dict if mode == "fine_tuning" else None
        model = _build_mode_model(args, mode=mode, init_state_dict=init_state).to(device)

        is_ft = mode == "fine_tuning"
        epochs = (args.ft_epochs if args.ft_epochs is not None else args.epochs) if is_ft else args.epochs
        lr = args.ft_lr if is_ft else args.lr
        lr_factor = args.backbone_lr_factor if is_ft else 1.0

        optimizer = _build_optimizer(
            model,
            optimizer_name=args.optimizer,
            lr=lr,
            weight_decay=args.weight_decay,
            backbone_lr_factor=lr_factor,
        )
        scheduler = _build_scheduler(args.scheduler, optimizer, epochs=epochs)

        print(
            f"\n=== Fold {fold} | {args.backbone} | {display_name} "
            f"(trainable={count_trainable_params(model):,}/{count_total_params(model):,}, "
            f"lr={lr:.1e}, epochs={epochs}) ==="
        )
        history = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epochs=epochs,
            metric=args.metric,
            patience=args.patience,
            scheduler=scheduler,
            max_grad_norm=args.max_grad_norm,
            restore_best=True,
            verbose=args.verbose,
            live=0,
            max_batches=args.max_batches,
        )

        # Save per-mode checkpoint, history JSON, and loss/metric curves
        ckpt_config = _build_checkpoint_config(
            args,
            mode=mode,
            fold=fold,
            model=model,
            split_info=split_info,
            augmentation=augmentation,
            include_tta=False,
        )
        mode_metrics = {
            f"best_val_{args.metric}": float(history["best_val_score"]),
            "best_epoch": int(history["best_epoch"]),
            "epochs_run": int(len(history["train_loss"])),
            "seconds": round(float(history["seconds"]), 2),
        }
        save_checkpoint(
            run_dir / f"fold_{fold}_{mode}.pt",
            model,
            config=ckpt_config,
            metrics=mode_metrics,
            history=history,
            metadata=run_metadata,
        )
        (run_dir / f"fold_{fold}_{mode}_history.json").write_text(
            json.dumps(to_json_safe(history), indent=2) + "\n",
            encoding="utf-8",
        )
        plot_history(
            history,
            max_epochs=epochs,
            title=f"Fold {fold} — {args.backbone} ({display_name})",
            save_path=run_dir / f"fold_{fold}_{mode}_curves.png",
            show=False,
        )

        trained_models[display_name] = model
        histories[display_name] = history
        mode_summaries[mode] = {
            **mode_metrics,
            "trainable_params": count_trainable_params(model),
            "total_params": count_total_params(model),
            "checkpoint": f"fold_{fold}_{mode}.pt",
        }
        if mode == "transfer_learning":
            tl_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    # Select best mode on this fold (protects against fine-tuning degradation vs transfer learning)
    best_mode = max(modes, key=lambda m: mode_summaries[m][f"best_val_{args.metric}"])
    best_display = MODE_DISPLAY_NAMES[best_mode]
    best_model = trained_models[best_display]

    # Save side-by-side comparison artifacts when multiple modes ran
    if len(modes) > 1:
        comp_df = compare_experiments(trained_models, histories, metric=args.metric)
        comp_df.to_csv(run_dir / f"fold_{fold}_comparison.csv")
        plot_experiment_comparison(
            histories,
            metric=args.metric,
            title=f"Fold {fold} — {args.backbone} Mode Comparison",
            save_path=run_dir / f"fold_{fold}_comparison.png",
            show=False,
        )

    # Compute OOF validation probabilities (with optional TTA) for the fold's best model
    oof_out = predict_proba(
        best_model,
        val_loader,
        device=device,
        tta_mode=args.tta_mode,
        max_batches=args.max_batches,
        log_polar=bool(split_info["log_polar"]),
    )
    assert oof_out["labels"] is not None and oof_out["ids"] is not None
    oof_metrics = compute_classification_metrics(oof_out["labels"], oof_out["preds"])
    oof_monitored = compute_score(oof_out["labels"], oof_out["preds"], metric=args.metric)

    print(f"\nFold {fold} best mode: {best_display} (TTA={args.tta_mode})")
    print_classification_metrics(oof_out["labels"], oof_out["preds"])

    # Persist the winning model checkpoint under fold_{fold}_best.pt for downstream evaluation
    best_config = _build_checkpoint_config(
        args,
        mode=best_mode,
        fold=fold,
        model=best_model,
        split_info=split_info,
        augmentation=augmentation,
        include_tta=True,
    )
    save_checkpoint(
        run_dir / f"fold_{fold}_best.pt",
        best_model,
        config=best_config,
        metrics={**oof_metrics, f"oof_{args.metric}": oof_monitored},
        history=histories[best_display],
        metadata=run_metadata,
    )

    oof_df = pd.DataFrame(
        {
            "id": oof_out["ids"],
            "fold": fold,
            "label": oof_out["labels"],
            "pred": oof_out["preds"],
            "best_mode": best_mode,
        }
    )
    probs = oof_out["probs"]
    for c in range(args.num_classes):
        oof_df[f"prob_{c}"] = probs[:, c]

    fold_summary = {
        "fold": fold,
        "n_train": split_info["n_train"],
        "n_gold_train": split_info["n_gold_train"],
        "n_pseudo_train": split_info["n_pseudo_train"],
        "n_val": split_info["n_val"],
        "best_mode": best_mode,
        "tta_mode": args.tta_mode,
        "oof_metrics": oof_metrics,
        f"oof_{args.metric}": oof_monitored,
        "modes": mode_summaries,
        "top_confusions": top_confusion_pairs(
            oof_out["labels"], oof_out["preds"], num_classes=args.num_classes, top_k=5
        ).to_dict(orient="records"),
    }
    return fold_summary, oof_df


def main(argv: list[str] | None = None) -> None:
    """Execute the CLI cross-validation training and OOF export workflow.

    Args:
        argv: Optional list of CLI argument strings; defaults to ``sys.argv[1:]``.

    Returns:
        None. Writes ``oof_predictions.csv``, ``run_summary.json``, per-fold
        checkpoints/plots under ``models/<backbone>/<folds>_<mode>_<timestamp>/``,
        and appends a summary entry to ``models/<backbone>/experiments.jsonl``.

    Raises:
        ValueError: If ``--init-checkpoint`` is combined with more than one fold.
    """
    args = build_parser().parse_args(argv)
    if args.init_checkpoint is not None and len(args.folds) > 1:
        raise ValueError("--init-checkpoint can only be used when training a single fold.")

    apply_plot_style()
    set_seed(args.seed)
    device = get_device(prefer_cuda=not args.prefer_cpu)
    run_metadata = collect_run_metadata(device=device, repo_root=REPO_ROOT)

    metadata_dir = args.metadata_dir if args.metadata_dir is not None else args.data_dir / "metadata"
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folds_tag = format_folds_tag(args.folds)
    run_name = args.run_name or f"{folds_tag}_{args.mode}_{timestamp}"
    backbone_dir = args.models_dir / args.backbone
    run_dir = backbone_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    experiment_log_path = (
        args.experiment_log if args.experiment_log is not None else backbone_dir / "experiments.jsonl"
    )

    print(f"Run directory: {run_dir}")
    print(f"Device: {device} | Backbone: {args.backbone} | Mode: {args.mode} | Folds: {args.folds}")

    fold_summaries: list[dict] = []
    oof_tables: list[pd.DataFrame] = []

    for fold in args.folds:
        fold_summary, fold_oof = train_fold(
            fold=fold,
            args=args,
            metadata_dir=metadata_dir,
            run_dir=run_dir,
            device=device,
            run_metadata=run_metadata,
        )
        fold_summaries.append(fold_summary)
        oof_tables.append(fold_oof)

    oof_all = pd.concat(oof_tables, ignore_index=True)
    oof_all.to_csv(run_dir / "oof_predictions.csv", index=False)

    overall_metrics = compute_classification_metrics(
        oof_all["label"].to_numpy(),
        oof_all["pred"].to_numpy(),
    )
    print(f"\n=== Overall OOF Metrics ({len(oof_all)} images across folds {args.folds}) ===")
    print_classification_metrics(oof_all["label"].to_numpy(), oof_all["pred"].to_numpy())

    summary = {
        "timestamp": run_metadata["timestamp"],
        "run_name": run_name,
        "backbone": args.backbone,
        "run_dir": str(run_dir),
        "device": str(device),
        "metadata": run_metadata,
        "args": to_json_safe(vars(args)),
        "overall_oof_metrics": overall_metrics,
        "folds": fold_summaries,
    }
    (run_dir / "run_summary.json").write_text(
        json.dumps(to_json_safe(summary), indent=2) + "\n",
        encoding="utf-8",
    )

    ledger_record = {
        "timestamp": run_metadata["timestamp"],
        "source": "cli_train",
        "run_name": run_name,
        "run_dir": str(run_dir),
        "backbone": args.backbone,
        "mode": args.mode,
        "folds": [int(f) for f in args.folds],
        "dry_run": args.max_batches is not None,
        "config": to_json_safe(vars(args)),
        "metrics": overall_metrics,
        "per_fold_metrics": {
            str(fs["fold"]): {"best_mode": fs["best_mode"], **fs["oof_metrics"]}
            for fs in fold_summaries
        },
        "metadata": run_metadata,
    }
    logged_path = append_experiment_log(experiment_log_path, ledger_record)
    print(f"\nArtifacts saved to {run_dir}")
    print(f"Experiment ledger updated: {logged_path}")


if __name__ == "__main__":
    main()
