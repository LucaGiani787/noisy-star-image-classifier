"""Synthetic unit tests for checkpointing, experiment tracking, calibration, blending, and CLIs."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from noisy_star_image_classifier.model import build_star_model
from noisy_star_image_classifier.utils import (
    append_experiment_log,
    apply_temperature,
    blend_probabilities,
    build_pseudo_labels,
    collect_run_metadata,
    compute_ece,
    export_submission,
    fit_temperature,
    format_folds_tag,
    load_checkpoint,
    load_model_from_checkpoint,
    save_checkpoint,
    to_json_safe,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_roundtrip_and_legacy_compat(tmp_path: Path) -> None:
    """Verify save/load round-trip with full config + metadata and legacy fallback."""
    model = build_star_model(
        backbone_name="convnext_base",
        mode="from_scratch",
        num_classes=10,
        pooling="gem",
        gem_p=2.5,
        use_hypercolumn=True,
    )
    meta = collect_run_metadata(device="cpu", repo_root=REPO_ROOT)
    ckpt_path = tmp_path / "convnext_test.pt"
    save_checkpoint(
        ckpt_path,
        model,
        config={
            "backbone": "convnext_base",
            "mode": "from_scratch",
            "fold": 0,
            "num_classes": 10,
            "dropout": 0.1,
            "pooling": "gem",
            "gem_p": 2.5,
            "use_hypercolumn": True,
            "hypercolumn_stages": list(model.hypercolumn_stages or ()),
            "lr": 1e-3,
            "batch_size": 16,
        },
        metrics={"best_val_weighted_f1": 0.85},
        history={"train_loss": [1.0], "val_loss": [0.9]},
        metadata=meta,
    )

    reloaded, payload = load_model_from_checkpoint(ckpt_path, device="cpu")
    assert payload["config"]["lr"] == pytest.approx(1e-3)
    assert payload["metadata"]["package_version"] == meta["package_version"]
    x = torch.randn(1, 3, 64, 64)
    model.eval()
    assert torch.allclose(model(x), reloaded(x), atol=1e-5)

    # Legacy checkpoint without 'metadata' key must load cleanly
    legacy_path = tmp_path / "legacy.pt"
    torch.save({"state_dict": {}, "config": {"backbone": "densenet161"}, "metrics": {}, "history": None}, legacy_path)
    legacy_payload = load_checkpoint(legacy_path)
    assert legacy_payload["metadata"] == {}


def test_tracking_helpers_and_jsonl_ledger(tmp_path: Path) -> None:
    """Verify metadata collection, fold tag formatting, JSON sanitization, and JSONL appends."""
    assert format_folds_tag([1]) == "fold1"
    assert format_folds_tag([0, 1, 2, 3, 4]) == "folds0-4"
    assert format_folds_tag([0, 2, 4]) == "folds0_2_4"
    with pytest.raises(ValueError):
        format_folds_tag([])

    meta = collect_run_metadata(device="cpu", repo_root=REPO_ROOT)
    assert meta["timestamp"].endswith("+00:00")
    assert meta["package_version"] is not None
    assert meta["python_version"] and meta["torch_version"]

    sanitized = to_json_safe({"p": Path("a/b"), "nan": float("nan"), "arr": np.array([1, 2])})
    assert sanitized["nan"] is None and sanitized["arr"] == [1, 2]

    ledger_path = tmp_path / "models" / "convnext_base" / "experiments.jsonl"
    append_experiment_log(ledger_path, {"source": "notebook", "score": 0.85, "metadata": meta})
    append_experiment_log(ledger_path, {"source": "cli_train", "score": 0.87})
    rows = [json.loads(line) for line in ledger_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 2
    assert all("timestamp" in row for row in rows)


def test_temperature_scaling_and_ece() -> None:
    """Verify post-hoc temperature scaling calibrates overconfident synthetic logits."""
    rng = np.random.default_rng(42)
    n_samples, n_classes = 300, 10
    labels = rng.integers(0, n_classes, size=n_samples)
    logits = rng.normal(0.0, 1.5, size=(n_samples, n_classes)).astype(np.float32)
    logits[np.arange(n_samples), labels] += 3.0
    # Artificially sharpen logits to create overconfidence
    overconfident_logits = logits * 4.0

    temp, summary = fit_temperature(overconfident_logits, labels)
    assert temp > 1.0
    assert summary["nll_after"] < summary["nll_before"]
    probs_cal = apply_temperature(overconfident_logits, temp)
    assert np.allclose(probs_cal.sum(axis=1), 1.0, atol=1e-5)
    assert compute_ece(probs_cal, labels) < summary["ece_before"]


def test_blend_probabilities_and_submission_export(tmp_path: Path) -> None:
    """Verify arithmetic and weighted geometric probability blending plus submission export."""
    p1 = np.array([[0.8, 0.2, 0.0], [0.1, 0.7, 0.2]], dtype=np.float32)
    p2 = np.array([[0.2, 0.8, 0.0], [0.2, 0.6, 0.2]], dtype=np.float32)
    blended = blend_probabilities([p1, p2], weights=[0.75, 0.25], mode="arithmetic")
    assert blended.shape == (2, 3)
    assert float(blended[0, 0]) == pytest.approx(0.65, rel=1e-5)
    assert np.allclose(blended.sum(axis=1), 1.0, atol=1e-5)

    # Weighted geometric mean: exact closed form & zero-probability numerical stability
    g_blended = blend_probabilities([p1, p2], weights=[0.75, 0.25], mode="geometric")
    assert g_blended.shape == (2, 3)
    assert np.isfinite(g_blended).all()
    assert np.allclose(g_blended.sum(axis=1), 1.0, atol=1e-5)
    # Closed-form check for row 0: (0.8^0.75 * 0.2^0.25) vs (0.2^0.75 * 0.8^0.25)
    raw0 = 0.8**0.75 * 0.2**0.25
    raw1 = 0.2**0.75 * 0.8**0.25
    assert float(g_blended[0, 0]) == pytest.approx(raw0 / (raw0 + raw1), rel=1e-5)
    assert float(g_blended[0, 2]) < 1e-8

    # Consensus sharpening: geometric mean penalizes near-zero veto harder than arithmetic mean
    v1 = np.array([[0.50, 0.49, 0.01]], dtype=np.float32)
    v2 = np.array([[0.01, 0.60, 0.39]], dtype=np.float32)
    arith = blend_probabilities([v1, v2], mode="arithmetic")
    geom = blend_probabilities([v1, v2], mode="geometric")
    assert float(geom[0, 0]) < float(arith[0, 0])
    assert float(geom[0, 1]) > float(arith[0, 1])

    # Single-model geometric mean equals normalized input
    single_g = blend_probabilities([p1], mode="geometric")
    assert np.allclose(single_g, p1, atol=1e-5)

    with pytest.raises(ValueError):
        blend_probabilities([p1, p2], mode="harmonic")
    with pytest.raises(ValueError):
        blend_probabilities([np.array([[-0.1, 1.1]], dtype=np.float32)], mode="geometric")

    # build_pseudo_labels records blend_mode in summary
    pseudo_df, pseudo_sum = build_pseudo_labels(
        [p1, p2],
        ids=["test_00000", "test_00001"],
        weights=[0.75, 0.25],
        min_confidence=0.5,
        blend_mode="geometric",
    )
    assert pseudo_sum["blend_mode"] == "geometric"
    assert len(pseudo_df) == 2

    ids = [f"test_{i:05d}" for i in range(5)]
    probs = np.eye(10, dtype=np.float32)[:5]
    out_csv, summary = export_submission(
        ids=ids,
        preds_or_probs=probs,
        output_path=tmp_path / "submission.csv",
        expected_ids=ids,
        num_classes=10,
    )
    assert out_csv.is_file()
    assert summary["n_rows"] == 5


@pytest.mark.parametrize("script_name", ["train.py", "evaluate.py", "check_repo_quality.py"])
def test_cli_help_entrypoints(script_name: str) -> None:
    """Verify CLI entrypoints import cleanly and print help under strict warning mode."""
    proc = subprocess.run(
        [sys.executable, "-W", "error::UserWarning", str(REPO_ROOT / "scripts" / script_name), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"{script_name} --help failed:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()
