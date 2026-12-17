"""Evaluation, multi-checkpoint ensembling, and validated Kaggle submission CLI.

Supports three seamless regimes with the same command-line interface:
  - Single checkpoint (e.g., one Fold-0 notebook checkpoint).
  - Single-backbone 5-fold CV ensemble (5 fold checkpoints).
  - Multi-backbone ensemble (e.g., DenseNet-161 + EfficientNetV2-M + ConvNeXt-Base).

During OOF evaluation, every fold is predicted strictly by checkpoints trained
without that fold. During test inference, all checkpoints are probability-blended
with optional deterministic TTA and validated strictly against Kaggle rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from noisy_star_image_classifier.dataset import (
    StarImageDataset,
    VALID_TRAIN_ONLY_ISSUES,
    VALID_TTA_MODES,
    create_test_dataloader,
    get_eval_transforms,
    load_fold_split,
    load_test_index,
)
from noisy_star_image_classifier.model import SUPPORTED_BACKBONES
from noisy_star_image_classifier.utils import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    VALID_BLEND_MODES,
    append_experiment_log,
    apply_plot_style,
    apply_temperature,
    blend_probabilities,
    collect_run_metadata,
    compute_classification_metrics,
    compute_ece,
    compute_score,
    export_submission,
    fit_temperature,
    get_device,
    load_checkpoint,
    load_model_from_checkpoint,
    plot_confusion_matrix,
    plot_reliability_diagram,
    predict_logits,
    predict_proba,
    print_classification_metrics,
    set_seed,
    to_json_safe,
    top_confusion_pairs,
)


def build_parser() -> argparse.ArgumentParser:
    """Construct the command-line parser for OOF evaluation and Kaggle submission export.

    Configures checkpoint selection (`--checkpoints` and/or `--checkpoint-dirs`),
    optional ensemble weights, deterministic TTA controls, output locations,
    and dry-run runtime options.

    Returns:
        Configured ``argparse.ArgumentParser`` instance.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate saved checkpoints (OOF) and generate a validated Kaggle submission CSV."
    )

    # Checkpoint inputs & ensembling weights
    parser.add_argument(
        "--checkpoints",
        type=Path,
        nargs="*",
        default=[],
        help="Explicit list of .pt checkpoint paths (1, 5, or multi-backbone).",
    )
    parser.add_argument(
        "--checkpoint-dirs",
        type=Path,
        nargs="*",
        default=[],
        help="Directories containing fold checkpoints discovered via --pattern.",
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="fold_*_best.pt",
        help="Glob pattern for --checkpoint-dirs (falls back to 'fold*_fine_tuning.pt' if empty).",
    )
    parser.add_argument(
        "--weights",
        type=float,
        nargs="*",
        default=None,
        help="Optional positive ensemble weights per checkpoint or per --checkpoint-dirs group.",
    )
    parser.add_argument(
        "--blend-mode",
        type=str,
        choices=VALID_BLEND_MODES,
        default="arithmetic",
        help="Ensemble probability blending rule: 'arithmetic' (default) or 'geometric' (weighted geometric mean).",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        choices=SUPPORTED_BACKBONES,
        default=None,
        help="Optional backbone override when loading raw state_dict files without config.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=None,
        help="Optional fold override when evaluating a single raw state_dict without config.",
    )

    # Paths & outputs
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    parser.add_argument("--metadata-dir", type=Path, default=None)
    parser.add_argument("--models-dir", type=Path, default=REPO_ROOT / "models")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--submission-path", type=Path, default=None)
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--experiment-log",
        type=Path,
        default=None,
        help=(
            "Optional JSONL ledger path (default: models/<backbone>/experiments.jsonl for "
            "single-backbone runs or models/ensemble/experiments.jsonl for multi-backbone runs)."
        ),
    )
    parser.add_argument(
        "--save-probs",
        action="store_true",
        help="Save blended test probabilities to test_probabilities.npz for post-hoc blending.",
    )

    # Evaluation & TTA controls
    parser.add_argument(
        "--tta-mode",
        type=str,
        choices=sorted(VALID_TTA_MODES),
        default="none",
        help="Deterministic TTA symmetry mode for OOF and test inference.",
    )
    parser.add_argument(
        "--benchmark-tta",
        action="store_true",
        help="Evaluate --tta-candidates on OOF and automatically pick the best mode for test.",
    )
    parser.add_argument(
        "--tta-candidates",
        type=str,
        nargs="+",
        choices=sorted(VALID_TTA_MODES),
        default=["none", "mirror", "flips", "rot90", "d4"],
        help="TTA modes benchmarked when --benchmark-tta is enabled.",
    )
    parser.add_argument("--skip-oof", action="store_true", help="Skip OOF validation evaluation.")
    parser.add_argument(
        "--exclude-val-issues",
        type=str,
        nargs="*",
        choices=sorted(VALID_TRAIN_ONLY_ISSUES),
        default=None,
        help="Optional quality issues excluded from OOF validation using fold-aligned training thresholds.",
    )
    parser.add_argument(
        "--calibrate-temperature",
        action="store_true",
        help="Fit leak-free post-hoc temperature scaling on held-out OOF logits before blending and test inference.",
    )
    parser.add_argument("--skip-test", action="store_true", help="Skip test inference and CSV export.")
    parser.add_argument("--num-classes", type=int, default=10)

    # Runtime knobs
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prefer-cpu", action="store_true")
    parser.add_argument(
        "--max-batches",
        type=int,
        default=None,
        help="Cap evaluation/test batches for fast local CPU dry runs.",
    )
    return parser


def _resolve_experiment_log_path(
    experiment_log: Path | None,
    models_dir: Path,
    backbones: Sequence[str],
) -> Path:
    """Resolve the destination JSONL ledger path for an evaluation run.

    Single-backbone evaluations append to ``models/<backbone>/experiments.jsonl``;
    multi-backbone ensembles append to ``models/ensemble/experiments.jsonl`` unless
    an explicit ``experiment_log`` override is provided.

    Args:
        experiment_log: Optional user-supplied ledger path override.
        models_dir: Root models directory containing per-backbone subdirectories.
        backbones: Ordered sequence of unique backbone identifiers evaluated.

    Returns:
        Destination ``Path`` for the append-only JSONL ledger.
    """
    if experiment_log is not None:
        return Path(experiment_log)
    if len(backbones) == 1:
        return Path(models_dir) / backbones[0] / "experiments.jsonl"
    return Path(models_dir) / "ensemble" / "experiments.jsonl"


def resolve_checkpoints_and_weights(
    checkpoints: list[Path],
    checkpoint_dirs: list[Path],
    pattern: str = "fold_*_best.pt",
    weights: list[float] | None = None,
) -> tuple[list[Path], list[float]]:
    """Resolve explicit and directory-discovered checkpoints alongside aligned weights.

    When ``--checkpoint-dirs`` is passed and ``len(weights) == len(checkpoint_dirs)``,
    applies each directory weight uniformly to all checkpoints discovered inside
    that directory so multi-backbone ensemble weighting stays concise.

    Args:
        checkpoints: Explicit list of checkpoint file paths.
        checkpoint_dirs: Directories scanned using ``pattern`` (falling back to
            ``'fold*_fine_tuning.pt'`` if ``pattern`` matches nothing).
        pattern: Glob pattern used inside each directory in ``checkpoint_dirs``.
        weights: Optional sequence of positive weights matching either the final
            checkpoint count or the number of ``checkpoint_dirs``.

    Returns:
        Tuple ``(resolved_paths, resolved_weights)`` of equal non-zero length.

    Raises:
        FileNotFoundError: If any explicit path or directory does not exist, or no
            checkpoints are found.
        ValueError: If ``weights`` length or values are invalid.
    """
    resolved: list[Path] = []
    dir_groups: list[list[Path]] = []

    for ckpt in checkpoints:
        p = Path(ckpt).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {p}")
        resolved.append(p)

    for directory in checkpoint_dirs:
        d = Path(directory).resolve()
        if not d.is_dir():
            raise FileNotFoundError(f"Checkpoint directory not found: {d}")
        matches = sorted(d.glob(pattern))
        if not matches and pattern == "fold_*_best.pt":
            matches = sorted(d.glob("fold*_fine_tuning.pt"))
        if not matches:
            raise FileNotFoundError(
                f"No checkpoints matching {pattern!r} (or 'fold*_fine_tuning.pt') in {d}."
            )
        dir_groups.append(matches)
        resolved.extend(matches)

    if not resolved:
        raise FileNotFoundError(
            "No checkpoints provided. Pass --checkpoints <file.pt ...> or --checkpoint-dirs <dir ...>."
        )

    # Deduplicate preserving order
    unique_paths: list[Path] = []
    seen: set[Path] = set()
    for path in resolved:
        if path not in seen:
            seen.add(path)
            unique_paths.append(path)

    if weights is None:
        return unique_paths, [1.0] * len(unique_paths)

    if any(w <= 0.0 or not np.isfinite(w) for w in weights):
        raise ValueError("All --weights values must be finite and strictly positive.")

    if len(weights) == len(unique_paths):
        return unique_paths, [float(w) for w in weights]

    if not checkpoints and dir_groups and len(weights) == len(dir_groups):
        expanded: list[float] = []
        for grp, w in zip(dir_groups, weights):
            expanded.extend([float(w)] * len(grp))
        if len(expanded) == len(unique_paths):
            return unique_paths, expanded

    raise ValueError(
        f"Received {len(weights)} weight(s) for {len(unique_paths)} checkpoint(s) "
        f"and {len(dir_groups)} checkpoint dir(s); provide one weight per checkpoint or per dir."
    )


def inspect_checkpoint_specs(
    checkpoint_paths: list[Path],
    weights: list[float],
    backbone_override: str | None = None,
    fold_override: int | None = None,
    default_num_classes: int = 10,
) -> list[dict]:
    """Read lightweight metadata from each checkpoint without keeping models in memory.

    Args:
        checkpoint_paths: Ordered list of checkpoint ``.pt`` files.
        weights: Aligned positive ensemble weight for each checkpoint.
        backbone_override: Optional backbone name fallback for raw state dicts.
        fold_override: Optional fold fallback for a single raw state dict.
        default_num_classes: Default number of classes if absent from ``config``.

    Returns:
        List of metadata dictionaries describing each checkpoint's path, weight,
        backbone, fold, image size, and RGB normalization statistics.
    """
    specs: list[dict] = []
    for path, weight in zip(checkpoint_paths, weights):
        payload = load_checkpoint(path, model=None, device="cpu")
        cfg = payload.get("config") or {}
        backbone = backbone_override or cfg.get("backbone")
        if not backbone:
            raise ValueError(
                f"Checkpoint {path} lacks 'backbone' in config; supply --backbone explicitly."
            )
        fold_val = cfg.get("fold") if cfg.get("fold") is not None else fold_override
        mean = tuple(float(v) for v in cfg.get("mean", IMAGENET_MEAN))
        std = tuple(float(v) for v in cfg.get("std", IMAGENET_STD))
        gamma_raw = cfg.get("gamma")
        gamma = float(gamma_raw) if gamma_raw is not None else None
        log_polar = bool(cfg.get("log_polar", False))
        pooling = str(cfg.get("pooling") or "gap")
        gem_p_raw = cfg.get("gem_p")
        gem_p = float(gem_p_raw) if gem_p_raw is not None else None
        use_hypercolumn = bool(cfg.get("use_hypercolumn", False))
        hc_stages_raw = cfg.get("hypercolumn_stages")
        hypercolumn_stages = [int(s) for s in hc_stages_raw] if hc_stages_raw is not None else None
        training_hparam_keys = (
            "pretrained",
            "fine_tuned_stages",
            "freeze_batch_norm",
            "augmentation",
            "exclude_issues",
            "exclude_val_issues",
            "pseudo_labels_path",
            "pseudo_min_confidence",
            "pseudo_max_per_class",
            "pseudo_weight",
            "pseudo_confidence_weighting",
            "n_gold_train",
            "n_pseudo_train",
            "batch_size",
            "eval_batch_size",
            "optimizer",
            "scheduler",
            "epochs",
            "base_epochs",
            "ft_epochs",
            "lr",
            "base_lr",
            "ft_lr",
            "backbone_lr_factor",
            "weight_decay",
            "label_smoothing",
            "use_class_weights",
            "patience",
            "max_grad_norm",
            "metric",
            "seed",
        )
        training_hparams = {k: cfg[k] for k in training_hparam_keys if k in cfg}
        ckpt_metadata = payload.get("metadata") or {}
        specs.append(
            {
                "path": path,
                "weight": float(weight),
                "backbone": str(backbone),
                "mode": str(cfg.get("mode", "unknown")),
                "fold": int(fold_val) if fold_val is not None else None,
                "num_classes": int(cfg.get("num_classes", default_num_classes)),
                "dropout": float(cfg.get("dropout", 0.1)),
                "pooling": pooling,
                "gem_p": gem_p,
                "use_hypercolumn": use_hypercolumn,
                "hypercolumn_stages": hypercolumn_stages,
                "image_size": int(cfg.get("image_size", 256)),
                "normalization": str(cfg.get("normalization", "imagenet")),
                "gamma": gamma,
                "log_polar": log_polar,
                "mean": mean,
                "std": std,
                "temperature": 1.0,
                "training_hyperparameters": training_hparams,
                "checkpoint_metadata": dict(ckpt_metadata),
            }
        )
    return specs


def _build_val_loader(
    data_dir: Path,
    metadata_dir: Path,
    fold: int,
    image_size: int,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    gamma: float | None = None,
    log_polar: bool = False,
    exclude_val_issues: Sequence[str] | None = None,
) -> DataLoader:
    """Build a deterministic validation DataLoader for one CV fold.

    Args:
        data_dir: Root directory containing competition images.
        metadata_dir: Directory containing ``folds.csv``.
        fold: Zero-based validation fold index.
        image_size: Input spatial resolution expected by the checkpoint.
        mean: Per-channel RGB normalization mean stored with the checkpoint.
        std: Per-channel RGB normalization std stored with the checkpoint.
        batch_size: Evaluation batch size.
        num_workers: Number of DataLoader worker processes.
        pin_memory: Whether to enable pinned host memory for CUDA transfers.
        gamma: Optional luminance-preserving gamma exponent stored with the checkpoint.
        log_polar: If True, apply centered ``LogPolarTransform`` matching the checkpoint.
        exclude_val_issues: Optional quality issue names excluded from validation
            using fold-aligned training thresholds.

    Returns:
        Unshuffled validation ``DataLoader`` yielding ``(images, labels, ids)``.
    """
    _, val_df = load_fold_split(
        metadata_dir,
        fold=fold,
        exclude_issues=None,
        exclude_val_issues=exclude_val_issues,
    )
    eval_tf = get_eval_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
        gamma=gamma,
        log_polar=log_polar,
    )
    val_ds = StarImageDataset(
        data_dir=data_dir,
        df=val_df,
        split="train",
        transform=eval_tf,
        labeled=True,
        return_id=True,
    )
    return DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )


def evaluate_oof(
    specs: list[dict],
    data_dir: Path,
    metadata_dir: Path,
    device: torch.device,
    tta_mode: str,
    batch_size: int,
    num_workers: int,
    num_classes: int,
    exclude_val_issues: Sequence[str] | None = None,
    calibrate_temperature: bool = False,
    blend_mode: str = "arithmetic",
    max_batches: int | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Compute leak-free Out-Of-Fold predictions by evaluating each fold with its held-out checkpoints.

    When ``calibrate_temperature=True``, fits a single positive temperature scalar
    strictly on each checkpoint's held-out validation logits before blending, records
    per-checkpoint and overall pre/post NLL and ECE metrics, and returns calibrated
    temperatures inside ``oof_summary['checkpoint_temperatures']``.

    Args:
        specs: Checkpoint metadata dictionaries produced by ``inspect_checkpoint_specs()``.
        data_dir: Root directory containing competition images.
        metadata_dir: Directory containing ``folds.csv``.
        device: Active PyTorch compute device.
        tta_mode: Deterministic TTA mode applied during validation inference.
        batch_size: Validation batch size.
        num_workers: DataLoader worker count.
        num_classes: Number of target classes.
        exclude_val_issues: Optional quality issue names excluded from OOF validation
            using each fold's training-derived thresholds.
        calibrate_temperature: If True, perform post-hoc temperature scaling per
            checkpoint on its held-out validation logits.
        blend_mode: Ensemble probability blending rule (``'arithmetic'`` or
            ``'geometric'``).
        max_batches: Optional batch cap for dry runs.

    Returns:
        Tuple ``(oof_df, oof_summary)`` containing stacked per-sample OOF
        predictions and global/per-fold classification (and optional calibration) metrics.

    Raises:
        ValueError: If no checkpoint carries a valid ``fold`` index.
    """
    by_fold: dict[int, list[dict]] = defaultdict(list)
    for spec in specs:
        if spec["fold"] is not None:
            by_fold[spec["fold"]].append(spec)

    if not by_fold:
        raise ValueError(
            "None of the supplied checkpoints specify a 'fold' in config. "
            "Pass --fold <k> for a single checkpoint or pass --skip-oof."
        )

    pin_memory = device.type == "cuda"
    oof_tables: list[pd.DataFrame] = []
    per_fold_metrics: dict[str, dict] = {}
    raw_probs_all: list[np.ndarray] = []
    cal_probs_all: list[np.ndarray] = []
    labels_all: list[np.ndarray] = []
    checkpoint_temperatures: dict[str, dict] = {}

    for fold in sorted(by_fold):
        fold_specs = by_fold[fold]
        loader_cache: dict[tuple, DataLoader] = {}
        fold_probs_list: list[np.ndarray] = []
        fold_raw_probs_list: list[np.ndarray] = []
        fold_weights: list[float] = []
        ref_ids: list[str] | None = None
        ref_labels: np.ndarray | None = None

        for spec in fold_specs:
            cache_key = (
                spec["image_size"],
                spec["mean"],
                spec["std"],
                spec["gamma"],
                spec["log_polar"],
            )
            if cache_key not in loader_cache:
                loader_cache[cache_key] = _build_val_loader(
                    data_dir=data_dir,
                    metadata_dir=metadata_dir,
                    fold=fold,
                    image_size=spec["image_size"],
                    mean=spec["mean"],
                    std=spec["std"],
                    batch_size=batch_size,
                    num_workers=num_workers,
                    pin_memory=pin_memory,
                    gamma=spec["gamma"],
                    log_polar=spec["log_polar"],
                    exclude_val_issues=exclude_val_issues,
                )

            model, _ = load_model_from_checkpoint(
                spec["path"],
                device=device,
                backbone_override=spec["backbone"],
                num_classes_override=spec["num_classes"],
                dropout_override=spec["dropout"],
            )
            if calibrate_temperature:
                out = predict_logits(
                    model,
                    loader_cache[cache_key],
                    device=device,
                    tta_mode=tta_mode,
                    max_batches=max_batches,
                    log_polar=spec["log_polar"],
                )
            else:
                out = predict_proba(
                    model,
                    loader_cache[cache_key],
                    device=device,
                    tta_mode=tta_mode,
                    max_batches=max_batches,
                    log_polar=spec["log_polar"],
                )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

            assert out["ids"] is not None and out["labels"] is not None
            if ref_ids is None:
                ref_ids = out["ids"]
                ref_labels = out["labels"]
            else:
                assert out["ids"] == ref_ids, f"Validation ID mismatch on fold {fold}."
                assert np.array_equal(out["labels"], ref_labels), f"Label mismatch on fold {fold}."

            if calibrate_temperature:
                opt_temp, cal_summary = fit_temperature(out["logits"], out["labels"])
                probs_use = apply_temperature(out["logits"], opt_temp)
                checkpoint_temperatures[str(spec["path"])] = cal_summary
                fold_raw_probs_list.append(out["probs"])
                fold_probs_list.append(probs_use)
            else:
                fold_probs_list.append(out["probs"])
            fold_weights.append(spec["weight"])

        assert ref_ids is not None and ref_labels is not None
        blended_probs = blend_probabilities(fold_probs_list, weights=fold_weights, mode=blend_mode)
        if calibrate_temperature:
            blended_raw = blend_probabilities(fold_raw_probs_list, weights=fold_weights, mode=blend_mode)
            raw_probs_all.append(blended_raw)
            cal_probs_all.append(blended_probs)
            labels_all.append(ref_labels)

        preds = blended_probs.argmax(axis=1).astype(np.int64)
        fold_metrics = compute_classification_metrics(ref_labels, preds)
        per_fold_metrics[str(fold)] = {
            "n_samples": int(len(ref_ids)),
            "n_models": int(len(fold_specs)),
            **fold_metrics,
        }

        fold_df = pd.DataFrame(
            {
                "id": ref_ids,
                "fold": fold,
                "label": ref_labels,
                "pred": preds,
            }
        )
        for c in range(num_classes):
            fold_df[f"prob_{c}"] = blended_probs[:, c]
        oof_tables.append(fold_df)

    oof_df = pd.concat(oof_tables, ignore_index=True)
    overall_metrics = compute_classification_metrics(
        oof_df["label"].to_numpy(),
        oof_df["pred"].to_numpy(),
    )
    calibration_summary: dict | None = None
    if calibrate_temperature and raw_probs_all:
        raw_cat = np.concatenate(raw_probs_all, axis=0)
        cal_cat = np.concatenate(cal_probs_all, axis=0)
        y_cat = np.concatenate(labels_all, axis=0)
        eps = 1e-12
        nll_before = float(-np.log(np.clip(raw_cat[np.arange(len(y_cat)), y_cat], eps, 1.0)).mean())
        nll_after = float(-np.log(np.clip(cal_cat[np.arange(len(y_cat)), y_cat], eps, 1.0)).mean())
        ece_before = compute_ece(raw_cat, y_cat)
        ece_after = compute_ece(cal_cat, y_cat)
        temps = [info["temperature"] for info in checkpoint_temperatures.values()]
        calibration_summary = {
            "mean_temperature": round(float(np.mean(temps)), 6),
            "nll_before": round(nll_before, 6),
            "nll_after": round(nll_after, 6),
            "nll_delta": round(nll_after - nll_before, 6),
            "ece_before": round(ece_before, 6),
            "ece_after": round(ece_after, 6),
            "ece_delta": round(ece_after - ece_before, 6),
            "per_checkpoint": checkpoint_temperatures,
            "_raw_probs": raw_cat,
            "_cal_probs": cal_cat,
            "_labels": y_cat,
        }

    summary = {
        "tta_mode": tta_mode,
        "blend_mode": blend_mode,
        "folds_evaluated": sorted(by_fold),
        "n_oof_samples": int(len(oof_df)),
        "overall_metrics": overall_metrics,
        "per_fold_metrics": per_fold_metrics,
        "calibration": calibration_summary,
    }
    return oof_df, summary


def run_test_inference(
    specs: list[dict],
    data_dir: Path,
    metadata_dir: Path,
    device: torch.device,
    tta_mode: str,
    batch_size: int,
    num_workers: int,
    blend_mode: str = "arithmetic",
    max_batches: int | None = None,
) -> tuple[list[str], np.ndarray, list[str]]:
    """Run blended test-set inference across all provided checkpoints with optional TTA.

    Args:
        specs: Checkpoint metadata dictionaries produced by ``inspect_checkpoint_specs()``.
        data_dir: Root directory containing competition ``test/`` images.
        metadata_dir: Directory containing ``test_index.csv``.
        device: Active PyTorch compute device.
        tta_mode: Deterministic TTA mode applied to every checkpoint.
        batch_size: Test inference batch size.
        num_workers: DataLoader worker count.
        blend_mode: Ensemble probability blending rule (``'arithmetic'`` or
            ``'geometric'``).
        max_batches: Optional batch cap for fast local dry runs.

    Returns:
        Tuple ``(predicted_ids, blended_probs, full_expected_ids)`` aligned to
        Kaggle submission ID order.
    """
    test_index_df = load_test_index(metadata_dir, data_dir=data_dir)
    full_expected_ids = test_index_df["id"].astype(str).tolist()

    pin_memory = device.type == "cuda"
    loader_cache: dict[tuple, DataLoader] = {}
    probs_list: list[np.ndarray] = []
    weights: list[float] = []
    ref_ids: list[str] | None = None

    for idx, spec in enumerate(specs, start=1):
        cache_key = (
            spec["image_size"],
            spec["mean"],
            spec["std"],
            spec["gamma"],
            spec["log_polar"],
        )
        if cache_key not in loader_cache:
            loader_cache[cache_key] = create_test_dataloader(
                data_dir=data_dir,
                metadata_dir=metadata_dir,
                batch_size=batch_size,
                image_size=spec["image_size"],
                mean=spec["mean"],
                std=spec["std"],
                gamma=spec["gamma"],
                log_polar=spec["log_polar"],
                num_workers=num_workers,
                pin_memory=pin_memory,
            )

        temp = float(spec.get("temperature", 1.0))
        repr_tag = "log_polar" if spec["log_polar"] else "cartesian"
        print(
            f"[Test {idx}/{len(specs)}] {spec['backbone']} (fold={spec['fold']}, repr={repr_tag}, "
            f"weight={spec['weight']:.3g}, tta={tta_mode}, T={temp:.3f}) <- {spec['path'].name}"
        )
        model, _ = load_model_from_checkpoint(
            spec["path"],
            device=device,
            backbone_override=spec["backbone"],
            num_classes_override=spec["num_classes"],
            dropout_override=spec["dropout"],
        )
        if temp != 1.0:
            out = predict_logits(
                model,
                loader_cache[cache_key],
                device=device,
                tta_mode=tta_mode,
                max_batches=max_batches,
                log_polar=spec["log_polar"],
            )
            test_probs_i = apply_temperature(out["logits"], temp)
        else:
            out = predict_proba(
                model,
                loader_cache[cache_key],
                device=device,
                tta_mode=tta_mode,
                max_batches=max_batches,
                log_polar=spec["log_polar"],
            )
            test_probs_i = out["probs"]
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        assert out["ids"] is not None
        if ref_ids is None:
            ref_ids = out["ids"]
        else:
            assert out["ids"] == ref_ids, f"Test ID order mismatch for checkpoint {spec['path']}."

        probs_list.append(test_probs_i)
        weights.append(spec["weight"])

    assert ref_ids is not None
    blended_probs = blend_probabilities(probs_list, weights=weights, mode=blend_mode)
    return ref_ids, blended_probs, full_expected_ids


def main(argv: list[str] | None = None) -> None:
    """Execute the OOF evaluation, multi-checkpoint ensembling, and Kaggle submission CLI.

    Args:
        argv: Optional sequence of command-line arguments; defaults to ``sys.argv[1:]``.

    Returns:
        None. Writes evaluation reports, confusion matrices, optional test
        probabilities, and the strictly validated ``submission.csv``.

    Raises:
        ValueError: If both ``--skip-oof`` and ``--skip-test`` are set or
            validation checks fail.
    """
    args = build_parser().parse_args(argv)
    if args.skip_oof and args.skip_test:
        raise ValueError("Cannot pass both --skip-oof and --skip-test; nothing to run.")
    if args.calibrate_temperature and args.skip_oof:
        raise ValueError(
            "--calibrate-temperature fits temperatures on OOF validation logits and cannot be combined with --skip-oof."
        )

    apply_plot_style()
    set_seed(args.seed)
    device = get_device(prefer_cuda=not args.prefer_cpu)
    run_metadata = collect_run_metadata(device=device, repo_root=REPO_ROOT)
    metadata_dir = args.metadata_dir if args.metadata_dir is not None else args.data_dir / "metadata"

    ckpt_paths, ckpt_weights = resolve_checkpoints_and_weights(
        checkpoints=args.checkpoints,
        checkpoint_dirs=args.checkpoint_dirs,
        pattern=args.pattern,
        weights=args.weights,
    )
    if args.fold is not None and len(ckpt_paths) > 1:
        raise ValueError("--fold override can only be used with a single checkpoint.")

    specs = inspect_checkpoint_specs(
        checkpoint_paths=ckpt_paths,
        weights=ckpt_weights,
        backbone_override=args.backbone,
        fold_override=args.fold,
        default_num_classes=args.num_classes,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"eval_{timestamp}"
    output_dir = args.output_dir if args.output_dir is not None else REPO_ROOT / "submissions" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    submission_path = (
        args.submission_path if args.submission_path is not None else output_dir / "submission.csv"
    )

    print(f"Output directory: {output_dir}")
    print(f"Device: {device} | Checkpoints: {len(specs)}")

    selected_tta = args.tta_mode
    tta_benchmark: dict[str, float] | None = None
    oof_summary: dict | None = None

    if not args.skip_oof:
        if args.benchmark_tta:
            tta_benchmark = {}
            best_oof_df: pd.DataFrame | None = None
            best_oof_summary: dict | None = None
            best_score = -1.0
            for candidate in args.tta_candidates:
                cand_df, cand_summary = evaluate_oof(
                    specs=specs,
                    data_dir=args.data_dir,
                    metadata_dir=metadata_dir,
                    device=device,
                    tta_mode=candidate,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    num_classes=args.num_classes,
                    exclude_val_issues=args.exclude_val_issues,
                    calibrate_temperature=args.calibrate_temperature,
                    blend_mode=args.blend_mode,
                    max_batches=args.max_batches,
                )
                score = compute_score(
                    cand_df["label"].to_numpy(),
                    cand_df["pred"].to_numpy(),
                    metric="weighted_f1",
                )
                tta_benchmark[candidate] = score
                print(f"OOF TTA '{candidate}': weighted_f1 = {score:.4f}")
                if score > best_score:
                    best_score = score
                    selected_tta = candidate
                    best_oof_df = cand_df
                    best_oof_summary = cand_summary
            assert best_oof_df is not None and best_oof_summary is not None
            oof_df, oof_summary = best_oof_df, best_oof_summary
            print(f"\nSelected best TTA mode on OOF: '{selected_tta}' (weighted_f1={best_score:.4f})")
        else:
            oof_df, oof_summary = evaluate_oof(
                specs=specs,
                data_dir=args.data_dir,
                metadata_dir=metadata_dir,
                device=device,
                tta_mode=selected_tta,
                batch_size=args.batch_size,
                num_workers=args.num_workers,
                num_classes=args.num_classes,
                exclude_val_issues=args.exclude_val_issues,
                calibrate_temperature=args.calibrate_temperature,
                blend_mode=args.blend_mode,
                max_batches=args.max_batches,
            )

        if args.calibrate_temperature and oof_summary.get("calibration") is not None:
            cal_info = oof_summary["calibration"]
            per_ckpt = cal_info["per_checkpoint"]
            for spec in specs:
                key = str(spec["path"])
                if key in per_ckpt:
                    spec["temperature"] = float(per_ckpt[key]["temperature"])
                    spec["calibration"] = per_ckpt[key]
            print(
                f"\n=== Post-Hoc Temperature Calibration (mean T={cal_info['mean_temperature']:.4f}) ===\n"
                f"  OOF NLL: {cal_info['nll_before']:.4f} -> {cal_info['nll_after']:.4f} ({cal_info['nll_delta']:+.4f})\n"
                f"  OOF ECE: {cal_info['ece_before']:.4f} -> {cal_info['ece_after']:.4f} ({cal_info['ece_delta']:+.4f})"
            )
            plot_reliability_diagram(
                probs_before=cal_info.pop("_raw_probs"),
                labels=cal_info.pop("_labels"),
                probs_after=cal_info.pop("_cal_probs"),
                temperature=cal_info["mean_temperature"],
                title=f"OOF Reliability Diagram (TTA={selected_tta})",
                save_path=output_dir / "oof_reliability_diagram.png",
                show=False,
            )

        y_true = oof_df["label"].to_numpy()
        y_pred = oof_df["pred"].to_numpy()
        print(
            f"\n=== OOF Evaluation ({len(oof_df)} images | folds={oof_summary['folds_evaluated']} | TTA={selected_tta}) ==="
        )
        print_classification_metrics(y_true, y_pred)

        oof_df.to_csv(output_dir / "oof_predictions.csv", index=False)
        plot_confusion_matrix(
            y_true,
            y_pred,
            num_classes=args.num_classes,
            normalize=False,
            title=f"OOF Confusion Matrix (Counts, TTA={selected_tta})",
            save_path=output_dir / "oof_confusion_matrix.png",
            show=False,
        )
        plot_confusion_matrix(
            y_true,
            y_pred,
            num_classes=args.num_classes,
            normalize=True,
            title=f"OOF Confusion Matrix (Normalized, TTA={selected_tta})",
            save_path=output_dir / "oof_confusion_matrix_norm.png",
            show=False,
        )
        top_conf = top_confusion_pairs(y_true, y_pred, num_classes=args.num_classes, top_k=15)
        top_conf.to_csv(output_dir / "oof_top_confusions.csv", index=False)

    submission_summary: dict | None = None
    if not args.skip_test:
        print(f"\n=== Test Inference (TTA={selected_tta} | blend={args.blend_mode}) ===")
        test_ids, test_probs, full_expected_ids = run_test_inference(
            specs=specs,
            data_dir=args.data_dir,
            metadata_dir=metadata_dir,
            device=device,
            tta_mode=selected_tta,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            blend_mode=args.blend_mode,
            max_batches=args.max_batches,
        )

        if args.max_batches is not None:
            expected_ids = full_expected_ids[: len(test_ids)]
            print(
                f"[DRY RUN] --max-batches={args.max_batches}: validating {len(test_ids)}/"
                f"{len(full_expected_ids)} test rows (do not submit dry-run CSV)."
            )
        else:
            expected_ids = full_expected_ids

        saved_sub, submission_summary = export_submission(
            ids=test_ids,
            preds_or_probs=test_probs,
            output_path=submission_path,
            expected_ids=expected_ids,
            num_classes=args.num_classes,
        )
        print(f"\nValidated Kaggle submission saved to: {saved_sub} ({submission_summary['n_rows']} rows)")
        print("Predicted test class distribution:")
        for c in range(args.num_classes):
            cnt = submission_summary["class_counts"][str(c)]
            pct = submission_summary["class_percentages"][str(c)]
            print(f"  Class {c}: {cnt:5d} ({pct:5.2f}%)")
        if submission_summary["missing_classes"]:
            print(f"WARNING: Missing predicted class(es): {submission_summary['missing_classes']}")

        if args.save_probs:
            probs_path = output_dir / "test_probabilities.npz"
            save_kwargs = {
                "ids": np.asarray(test_ids, dtype=str),
                "probs": test_probs,
                "checkpoints": np.asarray([str(s["path"]) for s in specs], dtype=str),
                "weights": np.asarray([s["weight"] for s in specs], dtype=np.float32),
                "tta_mode": np.asarray(selected_tta),
                "blend_mode": np.asarray(args.blend_mode),
            }
            if args.calibrate_temperature:
                save_kwargs["temperatures"] = np.asarray(
                    [float(s.get("temperature", 1.0)) for s in specs], dtype=np.float32
                )
            np.savez_compressed(probs_path, **save_kwargs)
            print(f"Saved blended test probabilities to: {probs_path}")

    unique_backbones = sorted({str(s["backbone"]) for s in specs})
    summary = {
        "timestamp": run_metadata["timestamp"],
        "run_name": run_name,
        "output_dir": str(output_dir),
        "backbones": unique_backbones,
        "device": str(device),
        "metadata": run_metadata,
        "selected_tta_mode": selected_tta,
        "blend_mode": args.blend_mode,
        "calibrate_temperature": bool(args.calibrate_temperature),
        "exclude_val_issues": list(args.exclude_val_issues) if args.exclude_val_issues else [],
        "tta_benchmark_weighted_f1": tta_benchmark,
        "checkpoints": specs,
        "oof_summary": oof_summary,
        "submission_path": str(submission_path) if submission_summary is not None else None,
        "submission_summary": submission_summary,
        "dry_run": args.max_batches is not None,
    }
    (output_dir / "eval_summary.json").write_text(
        json.dumps(to_json_safe(summary), indent=2) + "\n",
        encoding="utf-8",
    )

    experiment_log_path = _resolve_experiment_log_path(
        experiment_log=args.experiment_log,
        models_dir=args.models_dir,
        backbones=unique_backbones,
    )
    eval_metrics = oof_summary.get("overall_metrics") if isinstance(oof_summary, dict) else None
    cal_ledger = None
    if isinstance(oof_summary, dict) and isinstance(oof_summary.get("calibration"), dict):
        cal_ledger = {
            k: v
            for k, v in oof_summary["calibration"].items()
            if k != "per_checkpoint" and not str(k).startswith("_")
        }
    ledger_record = {
        "timestamp": run_metadata["timestamp"],
        "source": "cli_evaluate",
        "run_name": run_name,
        "output_dir": str(output_dir),
        "backbone": unique_backbones[0] if len(unique_backbones) == 1 else "ensemble",
        "backbones": unique_backbones,
        "n_checkpoints": len(specs),
        "folds": oof_summary.get("folds_evaluated") if isinstance(oof_summary, dict) else None,
        "dry_run": args.max_batches is not None,
        "config": {
            "checkpoints": [str(s["path"]) for s in specs],
            "weights": [float(s["weight"]) for s in specs],
            "blend_mode": args.blend_mode,
            "tta_mode": selected_tta,
            "benchmark_tta": bool(args.benchmark_tta),
            "calibrate_temperature": bool(args.calibrate_temperature),
            "exclude_val_issues": list(args.exclude_val_issues) if args.exclude_val_issues else [],
            "batch_size": int(args.batch_size),
            "seed": int(args.seed),
        },
        "metrics": eval_metrics,
        "calibration": cal_ledger,
        "submission_path": str(submission_path) if submission_summary is not None else None,
        "metadata": run_metadata,
    }
    logged_path = append_experiment_log(experiment_log_path, ledger_record)
    print(f"\nEvaluation artifacts saved to: {output_dir}")
    print(f"Experiment ledger updated: {logged_path}")


if __name__ == "__main__":
    main()
