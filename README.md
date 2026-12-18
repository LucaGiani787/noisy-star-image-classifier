# noisy-star-image-classifier

> **Note:** This repository does not reflect the actual challenge submission; it is intended solely for personal practice and experimentation.

Multi-class image classification of noisy 256×256 astronomical telescope imagery for the **Mission: Flying SPAGHETTI** Kaggle challenge.

---

## Mission: Flying SPAGHETTI

The Italian Space Agency has finally deployed **SPAGHETTI-1** (*Space Photography And Galactic High-resolution Exploration Telescope Technology Initiative*), a revolutionary telescope designed to classify stars across the galaxy.

Everything was going perfectly. Thousands of stellar images were streaming in, the scientists were celebrating, and the espresso machine was working overtime. Until something strange started happening: unexplained visual artifacts, bizarre color distortions, and suspiciously systematic disturbances began appearing in the telescope's images—with an uncanny resemblance to certain classified Area 51 files.

The mission is to classify the stars, identify corrupted observations, and uncover whatever is interfering with the telescope.

> **Trust the data. Question the noise. And keep watching the stars.**

---

## Task Overview

- **Input**: `256 × 256` RGB PNG images captured by SPAGHETTI-1.
- **Objective**: Multi-class image classification into **10 galaxy classes** (`0`–`9`).

### The SPAGHETTI-1 Archive

Welcome to Mission Control, cadet! SPAGHETTI-1 has been staring at the sky for weeks, and the scientists have sorted its best shots into 10 classes of galaxies. Mission Control, being Italian, named them after pasta shapes:

| Label | Class Name | Description |
| :---: | :--- | :--- |
| `0` | **Spaghetti alla rinfusa** | A tangled mess; nobody knows what happened here. |
| `1` | **Gemelli** | Two of them, getting a bit too close. |
| `2` | **Gnocchi** | Round, smooth, reassuringly boring. |
| `3` | **Ravioli** | Round-ish, smooth-ish, somewhere in between. |
| `4` | **Penne** | Smooth and cigar-shaped. |
| `5` | **Fusilli con la sbarra** | A spiral with a bar across the middle. |
| `6` | **Fusilli stretti** | A tightly wound spiral. |
| `7` | **Riccioli** | A loose, relaxed spiral. |
| `8` | **Linguine** | Thin and flat, seen from the side. |
| `9` | **Lasagna** | Flat, seen from the side, with a bump in the middle. |

One clean example of each class:

![One clean example of each galaxy class](assets/class_examples.png)

### Dataset Files

All images are RGB PNG files of `256 × 256` pixels.

| File | Description |
| :--- | :--- |
| `train/` | `4,328` training images, `train_00000.png` to `train_04327.png` |
| `test/` | `14,736` test images, `test_00000.png` to `test_14735.png` (no labels provided) |
| `train.csv` | The class of each training image: columns `id` (file name without extension) and `label` (`0` to `9`) |
| `sample_submission.csv` | A valid submission, with every test `id` |

## Evaluation

- **Leaderboard Metric**: **Weighted F1-Score**.
- **Submission File**: A `.csv` file with header `id,label`, predicting an integer class from `0` to `9` for each test `id`:

```csv
id,label
test_00000,3
test_00001,7
test_00002,0
```

## Rules & Policies

- **Data Usage Policy**: All external data sources are strictly prohibited. Work exclusively with the provided competition datasets.
- **Pre-trained Models**: General-purpose pre-trained models are permitted. Models designed specifically for space imagery are not.
- **Allowed Architectures**: Only Convolutional Neural Network (CNN) architectures are permitted (no Vision Transformers or non-CNN backbones).

---

## Setup

Requires Python `>=3.13` and [`uv`](https://docs.astral.sh/uv/):

```bash
uv sync
```

Place `train.csv`, `sample_submission.csv`, `train/`, and `test/` inside the local `data/` directory.

---

## Pipeline Overview

1. **EDA, Cleaning & Leakage-Free Splits (`notebooks/eda.ipynb`)** — Removes `332` alien intruders via K-Means on EfficientNet-B0 embeddings (`3,996` clean images), groups `387` D4 near-duplicate pairs (`237` groups), exports 5 `StratifiedGroupKFold` splits (`data/metadata/folds.csv`), and flags `high_noise`, `high_brightness`, and `label_conflict` per fold (`data_quality.csv`) for optional train/validation filtering (`--exclude-issues`, `--exclude-val-issues`).
2. **CNN Backbones & Optional Enhancements (`src/noisy_star_image_classifier/`)** — Supports three ImageNet-1K CNNs (`densenet161`, `efficientnet_v2_m`, `convnext_base`) across `from_scratch`, `transfer_learning`, and `fine_tuning`. Optional opt-in features include fold-only `"dataset"` normalization, mild luminance-preserving power-law stretching (`--gamma`, e.g. `0.85`), centered log-polar warping (`--log-polar`, linearizing spiral arms with zero default center translation and symmetry-exact angular $D_4$ TTA), learnable GeM pooling (`--pooling gem`), and multi-stage hypercolumn fusion (`--hypercolumn`).
3. **Training & Experiment Tracking (`scripts/train.py` & `notebooks/train_*.ipynb`)** — `scripts/train.py` is the sole `.pt` checkpoint writer, saving `fold_{k}_{mode}.pt`, `fold_{k}_best.pt` (with full hyperparameters and git/environment `metadata`), histories, curves, `oof_predictions.csv`, and `run_summary.json` under `models/<backbone>/<folds>_<mode>_<timestamp>/`. The three per-backbone notebooks (`train_densenet161.ipynb`, `train_efficientnet_v2_m.ipynb`, `train_convnext_base.ipynb`) are for interactive single-fold exploration and log complete timestamped records to `models/<backbone>/experiments.jsonl` without writing `.pt` files.
4. **Evaluation, Ensembling & Submissions (`scripts/evaluate.py`)** — Computes leak-free OOF metrics, supports deterministic TTA (`none`, `mirror`, `flips`, `rot90`, `d4`, or `--benchmark-tta`), optional per-checkpoint temperature scaling (`--calibrate-temperature`), and `--blend-mode arithmetic` or `geometric` across heterogeneous CNNs and mixed Cartesian + Log-Polar checkpoints. Writes validated Kaggle submissions (`submissions/<run_name>/submission.csv`), caches `test_probabilities.npz` (`--save-probs`), and logs runs to `models/<backbone>/experiments.jsonl` (or `models/ensemble/experiments.jsonl`).
5. **Pseudo-Labeling & Error Analysis** — `notebooks/pseudo_labeling.ipynb` blends teacher `test_probabilities.npz` archives (arithmetic or geometric) into versioned `submissions/pseudo_labels/pseudo_v<N>/pseudo_labels.csv` files for train-only sample-weighted student runs (`--pseudo-labels`). `notebooks/error_analysis_explainability.ipynb` audits errors by quality flag, confident mistakes, and Grad-CAM attention maps (Cartesian and Log-Polar).

---

## Running the Project

### 1. Generate Metadata & CV Splits
Run `notebooks/eda.ipynb` once to populate `data/metadata/` (`folds.csv`, `image_stats.csv`, `data_quality.csv`, `test_index.csv`).

### 2. Train Models (`scripts/train.py`)
```bash
# 5-fold ConvNeXt-Base (transfer learning -> fine-tuning) with D4 TTA
uv run python scripts/train.py \
  --backbone convnext_base \
  --mode fine_tuning \
  --folds 0 1 2 3 4 \
  --normalization dataset \
  --augmentation all \
  --label-smoothing 0.1 \
  --tta-mode d4

# Optional: Log-Polar or pseudo-labeled student training
uv run python scripts/train.py \
  --backbone convnext_base \
  --mode fine_tuning \
  --folds 0 1 2 3 4 \
  --log-polar \
  --pseudo-labels submissions/pseudo_labels/pseudo_v1/pseudo_labels.csv \
  --pseudo-weight 0.5 \
  --tta-mode d4
```

### 3. Evaluate, Ensemble & Export Submission (`scripts/evaluate.py`)
```bash
# Single-backbone 5-fold evaluation + cached test probabilities
uv run python scripts/evaluate.py \
  --checkpoint-dirs models/convnext_base/folds0-4_fine_tuning_20261217_230512 \
  --benchmark-tta \
  --save-probs \
  --run-name convnext_base_5fold

# Multi-backbone + Log-Polar geometric-mean ensemble with temperature calibration
uv run python scripts/evaluate.py \
  --checkpoint-dirs \
    models/densenet161/folds0-4_fine_tuning_20261217_230512 \
    models/efficientnet_v2_m/folds0-4_fine_tuning_20261217_230512 \
    models/convnext_base/folds0-4_fine_tuning_20261217_230512 \
    models/convnext_base/folds0-4_fine_tuning_logpolar \
  --weights 0.20 0.25 0.35 0.20 \
  --blend-mode geometric \
  --tta-mode d4 \
  --calibrate-temperature \
  --save-probs \
  --run-name ensemble_3backbones_logpolar
```

### 4. Inspect Experiment Ledgers
```python
import pandas as pd

df = pd.read_json("models/convnext_base/experiments.jsonl", lines=True)
df[["timestamp", "source", "mode", "metrics"]].tail(10)
```

---

## Testing & CI

Pull requests to `develop` or `main` automatically run `.github/workflows/ci.yml` (zero dataset required): static syntax/PEP 257/notebook checks (`scripts/check_repo_quality.py`) followed by synthetic CPU unit and CLI smoke tests (`tests/`). Run both locally with:

```bash
uv run python -W error::UserWarning scripts/check_repo_quality.py
uv run pytest -v
```

---

## Acknowledgments

This project was developed in collaboration with Alessandro Barbacetto and Luigi Cirillo up to the original challenge submission deadline, with subsequent experiments and pipeline refinements carried out independently by the author. Because additional experiments were conducted after the deadline, quantitative results reported in `report.pdf` may differ from those of the official challenge submission; nevertheless, the underlying methodology and ideas reflect those conceived and implemented throughout the entire challenge period. Full credit is extended to Alessandro Barbacetto and Luigi Cirillo for their foundational contributions and the shared experimental ideas that guided this work.
