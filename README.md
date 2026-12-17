# noisy-star-image-classifier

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

---

## Setup

This project uses [`uv`](https://docs.astral.sh/uv/) with Python `>=3.13`:

```bash
uv sync
```

Place the competition files (`train.csv`, `sample_submission.csv`, `train/`, and `test/`) inside the local `data/` directory.

---

## EDA & Data Cleaning

Run `notebooks/eda.ipynb` (backed by reusable utilities in `src/noisy_star_image_classifier/utils.py`) to execute the full exploratory analysis, anomaly/duplicate detection, leakage-free CV splitting, and metadata export pipeline:

1. **Integrity & Distribution Analysis** — Verifies `4,328` training and `14,736` test `256 x 256` RGB PNGs, measures the `8.96x` class imbalance (Class 2: `744` vs. Class 4: `83`), and establishes a majority-class dummy baseline (`0.0504` **Weighted F1**).
2. **Photometric, Color & Spatial Profiling** — Computes dataset-wide RGB statistics (mean `[0.2159, 0.2101, 0.2040]`, std `[0.1798, 0.1688, 0.1605]`), train-vs-test distributions, per-class color profiles, global/per-class mean images, and a statistical outlier gallery.
3. **Duplicate Detection & Grouping** — Screens exact MD5 hashes (`0` exact duplicates), 64-bit DCT perceptual hashes (pHash), and top-5 EfficientNet-B0 cosine similarity neighbors; verifies candidates under all 8 dihedral (D4) rotations/flips via Pearson pixel correlation (`pix_corr >= 0.98` yields `387` pairs across `237` groups, `553` images, `41` label-conflicting groups).
4. **Alien Intruder Detection** — Unsupervised 3-cluster K-Means on L2-normalized EfficientNet-B0 embeddings isolates `332` alien intruders (`7.67%`), leaving `3,996` clean star images.
5. **Cross-Validation & Cleaning Export** — Builds `5` leakage-free `StratifiedGroupKFold` splits keeping duplicate groups isolated within a single fold (`798–801` validation images per fold), computes fold-specific `train_only` photometric/conflict flags without touching validation folds, and exports versioned CSV/JSON metadata (including `folds.csv`, `data_quality.csv`, `global_exclusions.csv`, `data_version.json`, and `eda_summary.json`) to `data/metadata/`.

---

## Data Loading & Augmentation Pipeline

`src/noisy_star_image_classifier/dataset.py` consumes the exported metadata under `data/metadata/` and provides the PyTorch data layer for training, validation, and test inference:

1. **Leakage-Free Fold, Gamma Stretch, Log-Polar & Normalization Helpers** — `load_fold_split()` reads `folds.csv` and supports independent train-split filtering (`exclude_issues` via `data_quality.csv`) and leak-free validation-split filtering (`exclude_val_issues`, evaluated strictly with fold-aligned training thresholds from `cleaning_thresholds.csv` + `image_stats.csv`). Optional luminance-preserving power-law stretching (`GammaStretch`, enabled via `gamma`, off by default) scales RGB channels by the shared intensity factor $s = I^{\gamma - 1}$ to preserve color ratios and clamps to `[0, 1]` before normalization (keep mild, e.g. `0.75–0.90` to brighten faint outer arms or `1.10–1.25` to compress bright cores; avoid aggressive values `< 0.6` or `> 1.5`). Optional centered log-polar warping (`LogPolarTransform`, enabled via `log_polar=True`, off by default) maps Cartesian `(x, y)` into periodic angle $\theta \in [0, 2\pi)$ along rows and linear $\log r$ along columns so logarithmic spiral arms become straight diagonal lines; it automatically disables default affine translation (`translate="auto" -> None`) to keep galaxies locked on the polar origin. `get_normalization_stats()` supports both `"imagenet"` stats and fold-only `"dataset"` RGB stats computed strictly on gold training images via `compute_fold_rgb_stats()` (applying `gamma` and/or `LogPolarTransform` first when active).
2. **Lazy Disk-Backed Dataset (`StarImageDataset`)** — Decodes `256 x 256` RGB PNGs on demand across labeled `(image, label)`, OOF `(image, label, id)`, and unlabeled test `(image, id)` modes without preloading raw image tensors into RAM/VRAM.
3. **Composable `torchvision.transforms.v2` Pipelines & TTA** — `get_train_transforms()` supports composable atomic families (`geometric`, `photometric`, `erasing`, `cutouts`), shortcuts (`none`, `three_families`, `all`), arbitrary family lists (e.g., `["geometric", "photometric"]`), and optional per-transform overrides. When `log_polar=True`, Cartesian geometric and photometric augmentations run before `LogPolarTransform` (with zero default center translation) so rotations and flips remain physically valid. Solid `RandomErasing(value=0.0)` is placed before `Normalize` for `"imagenet"` stats and after `Normalize` for `"dataset"` stats; small random-noise cutouts (`value="random"`) always run after `Normalize`. `get_tta_views(..., log_polar=False)` provides deterministic TTA views up to the full 8-symmetry `d4` dihedral group — automatically using symmetry-exact angular cyclic rolls and $\theta$-flips (never transposing $\theta \leftrightarrow \log r$ and never shifting the galaxy center) when `log_polar=True`.
4. **Reproducible `DataLoader` Factories** — `create_fold_dataloaders()` wires fold splitting, normalization, transforms, seeded shuffling (`_seed_worker` + `torch.Generator`), and training-fold `compute_class_weights()` into `(train_loader, val_loader, split_info)`. `create_test_dataloader()` builds an unshuffled test loader aligned 1-to-1 with `test_index.csv` (`14,736` images).

```python
from pathlib import Path
from noisy_star_image_classifier.dataset import create_fold_dataloaders, create_test_dataloader

data_dir = Path("data")
metadata_dir = data_dir / "metadata"

train_loader, val_loader, split_info = create_fold_dataloaders(
    data_dir=data_dir,
    metadata_dir=metadata_dir,
    fold=0,
    batch_size=32,
    augmentation=["geometric", "photometric"],
    normalization="imagenet",
    gamma=None,  # optional mild luminance-preserving stretch (e.g., 0.85; avoid aggressive values)
    log_polar=False,  # optional centered (angle, log-radius) representation for spiral morphology
    exclude_issues=None,  # optionally filter training split: ["high_noise", "high_brightness", "label_conflict"]
    exclude_val_issues=["high_noise", "high_brightness"],  # optionally filter validation split using training-fold thresholds
)
test_loader = create_test_dataloader(
    data_dir=data_dir,
    metadata_dir=metadata_dir,
    mean=split_info["mean"],
    std=split_info["std"],
    gamma=split_info["gamma"],
    log_polar=split_info["log_polar"],
)
```

### Cleaning & Exclusion Policy

Only the `332` alien intruders are **globally excluded** in `notebooks/eda.ipynb` before building `folds.csv`. The quality issues — `high_noise` (top 5% per fold, `NOISE_QUANTILE = 0.95`), `high_brightness` (top 5% per fold, `BRIGHTNESS_QUANTILE = 0.95`), and `label_conflict` — are **only flagged** during EDA (`data_quality.csv` and `cleaning_thresholds.csv`). Training and validation splits can then be filtered independently via `exclude_issues` (train split) and `exclude_val_issues` (validation split, evaluated strictly against each fold's training-derived cutoffs — e.g., keeping noisy/bright stars in training as natural regularization while excluding test-absent extremes from validation, or passing `--exclude-val-issues` to `scripts/train.py` and `scripts/evaluate.py`). To adjust the percentile cutoffs, edit `NOISE_QUANTILE` / `BRIGHTNESS_QUANTILE` in Section 12.1 of `notebooks/eda.ipynb` and re-run Sections 12.1–12.2 (`export_cleaned_dataset()`).

> **Avoid double filtering:** Do not remove `high_noise` or `high_brightness` globally before regenerating `folds.csv` while still passing them in `exclude_issues`. Because `build_cleaning_decisions()` flags a relative top-5% quantile of *whatever remains*, combining global removal with `exclude_issues` silently cuts a second 5% slice (and global removal also strips noisy/bright stars from validation, making CV scores optimistic and non-comparable to the `3,996`-image split). If you ever regenerate `folds.csv`, always regenerate `data_quality.csv` alongside it so fold-specific flags stay aligned with the new validation splits.

---

## Model Architectures & Training Pipeline

`src/noisy_star_image_classifier/model.py`, `src/noisy_star_image_classifier/utils.py`, and `scripts/train.py` implement the configurable 3-regime modeling and cross-validation pipeline for both interactive per-backbone notebooks and CLI runs:

1. **Supported General-Purpose Backbones (`model.py`)** — `StarClassifier` wraps three general-purpose ImageNet-1K `torchvision` architectures with architecture-safe classifier heads, optional learnable Generalized Mean spatial pooling (`GeM2d`, enabled via `pooling="gem"` and `gem_p >= 1.0`, AMP-safe in float32; defaults to `"gap"`), optional multi-stage hypercolumn feature fusion (`use_hypercolumn=True`, pooling and applying per-stage `LayerNorm` across multiple semantic scales before concatenation; disabled by default), stage-level freezing (`set_trainable_stages`), `.train()` overrides keeping frozen stages and optional `BatchNorm2d` layers in `.eval()`, differential `parameter_groups()`, `stage_layers()`, and probability/logit `Ensemble`:
   - `densenet161` (`12` feature stages, `26.5M` params; default hypercolumn stages `(6, 8, 11)` → `5,088` fused channels)
   - `efficientnet_v2_m` (`9` feature stages, `52.9M` params; default hypercolumn stages `(3, 5, 8)` → `1,536` fused channels)
   - `convnext_base` (`8` feature stages, `87.6M` params; preserves `LayerNorm2d` + `Flatten`; default hypercolumn stages `(3, 5, 7)` → `1,792` fused channels)
2. **Three Training Regimes (`build_star_model()`)** — Every supported backbone can be trained in three modes:
   - `from_scratch`: random initialization with all stages and BatchNorm active.
   - `transfer_learning`: ImageNet-1K pretrained backbone frozen (`trainable_stages=0`), training only the 10-class head.
   - `fine_tuning`: warm-started from transfer learning (or a saved checkpoint), unfreezing the last `fine_tuned_stages` stages with `freeze_batch_norm=True` by default.
3. **Training Engine, TTA & Diagnostics (`utils.py`)** — `train_one_epoch()`, `evaluate()`, and `fit()` run CUDA mixed precision (`torch.autocast` + `GradScaler`, auto-disabled on CPU), monitor a configurable metric (`weighted_f1` default, plus `macro_f1` and `accuracy`), step optional LR schedulers, restore best weights on early stopping, and support live notebook curves (`plot_history()`). `predict_proba()` / `evaluate_tta_modes()` run AMP-safe inference with deterministic TTA (`none`, `mirror`, `flips`, `rot90`, `d4`), `save_checkpoint()` / `load_checkpoint()` persist weights alongside full hyperparameters, metrics, history, and runtime `metadata`, `collect_run_metadata()` / `append_experiment_log()` capture git/package/environment provenance into append-only `.jsonl` ledgers, and `record_gradients()` / `plot_gradient_histograms()`, `compare_experiments()`, `plot_experiment_comparison()`, and `top_confusion_pairs()` support notebook diagnostics.
4. **Configurable CV Training CLI (`scripts/train.py`)** — Sole entrypoint for saving `.pt` model checkpoints. Runs any backbone in `from_scratch`, `transfer_learning`, `fine_tuning`, or `all` mode across 1 or 5 folds (supporting optional `--pooling gem --gem-p`, `--hypercolumn` / `--hypercolumn-stages`, `--gamma` stretching, `--log-polar` representation, `--normalization`, `--augmentation`, quality filtering, and pseudo-labeling) and exports checkpoints (`fold_{f}_{mode}.pt`, `fold_{f}_best.pt`, each embedding full architecture/data/optimization hyperparameters plus git and environment `metadata`), per-mode histories (`fold_{f}_{mode}_history.json`), learning curves (`fold_{f}_{mode}_curves.png`), mode comparison tables/plots, `oof_predictions.csv`, and `run_summary.json` into `models/<backbone>/<folds>_<mode>_<timestamp>/` (or `models/<backbone>/<run_name>/`), while appending a timestamped summary record to `models/<backbone>/experiments.jsonl`.

```bash
# Example: run all 3 modes on Fold 0 with EfficientNetV2-M
uv run python scripts/train.py \
  --backbone efficientnet_v2_m \
  --mode all \
  --folds 0 \
  --epochs 100 \
  --lr 1e-3 \
  --ft-lr 1e-5 \
  --patience 25 \
  --metric weighted_f1 \
  --augmentation geometric photometric \
  --normalization imagenet

# Example: full 5-fold transfer learning -> fine-tuning with ConvNeXt-Base and TTA
uv run python scripts/train.py \
  --backbone convnext_base \
  --mode fine_tuning \
  --folds 0 1 2 3 4 \
  --tta-mode d4

# Example: 5-fold Log-Polar ConvNeXt-Base for complementary spiral-arm features
uv run python scripts/train.py \
  --backbone convnext_base \
  --mode fine_tuning \
  --folds 0 1 2 3 4 \
  --log-polar \
  --tta-mode d4
```

### Per-Backbone Training Notebooks

For interactive experimentation and hyperparameter tuning, three dedicated 9-section notebooks import the shared package utilities without duplicating training code:

- `notebooks/train_densenet161.ipynb` — **DenseNet-161** (`12` feature stages, `26.5M` params, `BATCH_SIZE = 32`, `FINE_TUNED_STAGES = 12`, `FREEZE_BATCH_NORM = True`).
- `notebooks/train_efficientnet_v2_m.ipynb` — **EfficientNetV2-M** (`9` feature stages, `52.9M` params, `BATCH_SIZE = 32`, `FINE_TUNED_STAGES = 9`, `FREEZE_BATCH_NORM = True`).
- `notebooks/train_convnext_base.ipynb` — **ConvNeXt-Base** (`8` feature stages, `87.6M` params, `BATCH_SIZE = 16`, `FINE_TUNED_STAGES = 8`, `FREEZE_BATCH_NORM = False`).

Each notebook centralizes all tunable settings in **Section 2** (`FOLD`, `AUGMENTATION`, `NORMALIZATION`, `GAMMA`, `LOG_POLAR`, `EXCLUDE_ISSUES`, `EXCLUDE_VAL_ISSUES`, `PSEUDO_LABELS_PATH`, `PSEUDO_WEIGHT`, `LEARNING_RATE`, `FINE_TUNING_LEARNING_RATE`, `BACKBONE_LR_FACTOR`, `DROPOUT_RATE`, `POOLING`, `GEM_P`, `USE_HYPERCOLUMN`, `HYPERCOLUMN_STAGES`, `FINE_TUNED_STAGES`, `TL_CHECKPOINT_PATH`, `METRIC = "weighted_f1"`, `PATIENCE`, `USE_CLASS_WEIGHTS`, `LABEL_SMOOTHING`, `SCHEDULER_TYPE`, `CALIBRATE_TEMPERATURE`, and `MAX_BATCHES`), trains **From Scratch**, **Transfer Learning**, and **Fine-Tuning** with live loss/metric curves and per-stage gradient histograms, compares all three regimes, and benchmarks deterministic TTA modes (`none`, `mirror`, `flips`, `rot90`, `d4`) alongside per-class recall, optional post-hoc temperature calibration (`fit_temperature()` / `plot_reliability_diagram()`), and top confusion pairs. Model `.pt` saving is handled exclusively by `scripts/train.py`; instead of overwriting `.pt` files, each notebook appends complete timestamped JSON records (all hyperparameters, metrics, per-epoch history, validation/TTA/calibration results, and git/environment provenance) to `models/<backbone>/experiments.jsonl`.

### Experiment Tracking & Ledger Inspection

Every CLI training run (`scripts/train.py`), single-backbone evaluation run (`scripts/evaluate.py`), and notebook experimentation run appends a timestamped JSON line to `models/<backbone>/experiments.jsonl` (multi-backbone ensemble evaluations log to `models/ensemble/experiments.jsonl`, overridable via `--experiment-log`). Every entry includes UTC `timestamp`, `source`, full hyperparameters, evaluation metrics, and `metadata` (package version, git SHA/branch/dirty flag, Python/PyTorch/`torchvision`/CUDA/cuDNN versions, GPU model, and OS/CPU). Load and rank past runs in pandas with:

```python
import pandas as pd

df = pd.read_json("models/convnext_base/experiments.jsonl", lines=True)
df[["timestamp", "source", "mode", "metrics"]].tail(10)
```

---

## Evaluation, Ensembling & Kaggle Submission

`scripts/evaluate.py` (backed by `load_model_from_checkpoint()`, `blend_probabilities()`, `predict_logits()`, `fit_temperature()`, `apply_temperature()`, `compute_ece()`, `plot_reliability_diagram()`, `plot_confusion_matrix()`, `validate_submission()`, and `export_submission()` in `src/noisy_star_image_classifier/utils.py`) evaluates saved checkpoints and generates strictly validated Kaggle submissions:

1. **Flexible Checkpoint Discovery, Blending & Mixed-Representation Ensembles** — Accepts 1 checkpoint (`--checkpoints`), 5 fold checkpoints, or multiple run directories (`--checkpoint-dirs`, matching `fold_*_best.pt` or falling back to `fold*_fine_tuning.pt`) with optional per-checkpoint or per-directory `--weights` and `--blend-mode` (`arithmetic` default or `geometric` weighted geometric mean / log-opinion pool). Each checkpoint is automatically reconstructed and evaluated with its own stored `pooling`, `gem_p`, `use_hypercolumn`, `hypercolumn_stages`, `image_size`, `gamma`, `log_polar`, `mean`, and `std` (automatically matching Cartesian vs. Log-Polar DataLoaders and TTA symmetries so Cartesian and Log-Polar models can be ensembled in one command), while `eval_summary.json` records each checkpoint's embedded training hyperparameters and provenance metadata alongside the evaluation run's own `collect_run_metadata()` snapshot and updates the JSONL experiment ledger.
2. **Leak-Free Out-Of-Fold (OOF) Evaluation** — Evaluates each validation fold strictly with checkpoints trained without that fold, computes global and per-fold **Weighted F1** / Macro F1 / Accuracy, supports `--benchmark-tta` to auto-select the highest-Weighted-F1 TTA symmetry mode (`none`, `mirror`, `flips`, `rot90`, `d4`), and exports `oof_predictions.csv`, raw and normalized confusion matrices (`oof_confusion_matrix.png`, `oof_confusion_matrix_norm.png`), and `oof_top_confusions.csv`.
3. **Optional Post-Hoc Temperature Scaling (`--calibrate-temperature`)** — Off by default (`T = 1.0`). When enabled, fits one positive scalar temperature `T` per checkpoint strictly on its held-out OOF validation logits via L-BFGS NLL minimization (`fit_temperature()`), logs pre/post NLL and Expected Calibration Error (`compute_ece()`) in `eval_summary.json`, saves `oof_reliability_diagram.png`, and applies the learned temperatures before multi-model probability blending and test inference (useful when blending heterogeneous architectures or un-compressing probabilities from label-smoothed teachers prior to pseudo-labeling).
4. **Validated Test Inference & Submission Export** — Probability-blends all provided checkpoints across the `14,736` unlabeled `data/test/` images in exact `test_index.csv` order, verifies exact `id,label` header, row count, ID alignment, zero NaNs/duplicates, and integer labels in `0..9` both before and after disk write, logs predicted class distributions, writes `submissions/<run_name>/submission.csv`, and optionally caches `test_probabilities.npz` (`--save-probs`, including learned `temperatures` when calibrated).

```bash
# 1. Single checkpoint -> first validated Kaggle submission
uv run python scripts/evaluate.py \
  --checkpoints models/densenet161/fold0_fine_tuning_20261217_230512/fold_0_best.pt \
  --tta-mode d4 \
  --run-name densenet161_fold0

# 2. Full 5-fold single-backbone OOF TTA benchmark + submission
uv run python scripts/evaluate.py \
  --checkpoint-dirs models/efficientnet_v2_m/folds0-4_fine_tuning_20261217_230512 \
  --benchmark-tta \
  --save-probs \
  --run-name effnetv2m_5fold

# 3. Multi-backbone + Log-Polar geometric-mean ensemble with temperature calibration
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
  --run-name ensemble_3backbones_logpolar_geom
```

---

## Error Analysis & Explainability

`notebooks/error_analysis_explainability.ipynb` (backed by reusable diagnostics in `src/noisy_star_image_classifier/utils.py`) audits trained checkpoints (`densenet161`, `efficientnet_v2_m`, `convnext_base`) and OOF predictions across four diagnostic stages:

1. **OOF Error Profiling & Quality-Stratified Breakdown** — Loads any saved checkpoint (or precomputed `oof_predictions.csv`), reports Accuracy, Macro F1, leaderboard **Weighted F1**, raw/normalized confusion matrices, per-class recall, and top-10 confusion pairs, and slices performance via `summarize_errors_by_quality()` across `clean (unflagged)`, `high_noise`, `high_brightness`, and `label_conflict` subsets using fold-aligned training thresholds without leakage.
2. **Most Confident Mistakes Inspector** — `find_most_confident_mistakes()` ranks misclassified OOF predictions by highest predicted-class confidence (`pred_confidence`, `true_confidence`, `confidence_margin`) enriched with photometric and quality flags, and `plot_most_confident_mistakes()` renders an annotated visual gallery to spot likely label conflicts or artifact-driven errors.
3. **Class-Specific & Multi-Stage Grad-CAM** — `grad_cam()` (cloned activations + tensor gradient hooks, safe on frozen transfer-learning backbones and in-place activations across all three architectures) and `show_cam_overlays()` compare **Predicted-Class** vs. **True-Class** spatial attention on correct predictions and mistakes, and trace attention progression across semantic stages (`default_gradcam_layers()`).
4. **Attention Contours & Spatial Shift Check** — `plot_attention_masks()` highlights thresholded attention contours (`>= 0.5`) over star images, and horizontal spatial-shift Grad-CAM overlays (`-48 px`, `0 px`, `+48 px`) verify that the network tracks the astronomical object rather than static frame borders or background noise.

---

## Semi-Supervised Pseudo-Labeling (Optional)

Pseudo-labeling leverages the competition's `14,736` unlabeled test images (`data/test/`, zero external data) to expand training splits while keeping validation strictly anchored on labeled images. The feature is **disabled by default** (`pseudo_labels_path=None`) across all data loaders, CLI scripts, and notebooks:

1. **Teacher Blending, Visual QA & Export (`notebooks/pseudo_labeling.ipynb`)** — Uses `load_test_probabilities()`, `align_teacher_archives()`, `build_pseudo_labels()`, and `plot_pseudo_label_summary()` in `src/noisy_star_image_classifier/utils.py` to blend one or more cached `test_probabilities.npz` archives (exported by `scripts/evaluate.py --save-probs`, supporting both `arithmetic` and `geometric` `BLEND_MODE` and displaying learned teacher temperatures when `--calibrate-temperature` was enabled), sweep confidence thresholds (`0.80`–`0.99`), enforce optional top-1/top-2 margin, multi-teacher agreement, and per-class caps (`MAX_PER_CLASS`), visually inspect accepted per-class grids and borderline rejected test images, and write a verified `pseudo_labels.csv` alongside `pseudo_label_summary.json` and `pseudo_label_summary.png` under `submissions/pseudo_labels/<run_name>/`.
2. **Train-Only Merging & Leakage Safeguards (`dataset.py`)** — `load_pseudo_labels()`, `load_fold_split()`, and `create_fold_dataloaders()` validate all pseudo-label IDs against `test_index.csv`, merge pseudo-labeled test rows strictly into `train_df` (never `val_df`, supporting an optional `fold` column for per-fold teachers), and fit `"dataset"` RGB normalization statistics exclusively on gold labeled training stars.
3. **Sample-Weighted Semi-Supervised Loss (`dataset.py`, `utils.py`, `scripts/train.py`, `notebooks/train_*.ipynb`)** — `StarImageDataset(..., return_weight=True)` and `_compute_weighted_loss()` assign weight `1.0` to gold labeled images and `pseudo_weight` (default `0.5`, optionally scaled by teacher confidence via `--pseudo-confidence-weighting` / `PSEUDO_CONFIDENCE_WEIGHTING = True`) to pseudo-labeled samples while preserving class weights and label smoothing.

```bash
# Example: 5-fold ConvNeXt-Base student training with confidence-weighted pseudo-labels
uv run python scripts/train.py \
  --backbone convnext_base \
  --mode fine_tuning \
  --folds 0 1 2 3 4 \
  --normalization dataset \
  --augmentation all \
  --label-smoothing 0.1 \
  --max-grad-norm 1.0 \
  --exclude-val-issues high_noise high_brightness \
  --pseudo-labels submissions/pseudo_labels/pseudo_v1/pseudo_labels.csv \
  --pseudo-weight 0.5 \
  --pseudo-confidence-weighting \
  --run-name convnext_base_5fold_pseudo
```

---

## Testing & Continuous Integration

Pull requests targeting `develop` or `main` automatically run the lightweight GitHub Actions workflow in `.github/workflows/ci.yml` without requiring any competition dataset files:

1. **Static Quality & Notebook Checks (`scripts/check_repo_quality.py`)** — Runs on Python `3.13` (standard library only) to verify `py_compile` syntax, strict AST PEP 257 docstrings across `src/` and `scripts/`, notebook JSON/nbformat/syntax/markdown-pairing integrity across `notebooks/*.ipynb`, `pyproject.toml` metadata, and zero emojis in markdown documentation.
2. **Synthetic Unit & CLI Smoke Tests (`tests/`)** — Runs `pytest -v` (enforcing `error::UserWarning`) on CPU-only PyTorch wheels covering `GammaStretch`, transforms, `StarImageDataset`, all three backbones with GAP/GeM/hypercolumn fusion + Grad-CAM, checkpoint/JSONL tracking round-trips, temperature calibration/ECE, probability blending, submission validation, and CLI `--help` entrypoints.

Run the exact same checks locally before opening a PR:

```bash
uv run python -W error::UserWarning scripts/check_repo_quality.py
uv run pytest -v
```
