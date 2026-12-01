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

- **Input**: `256 × 256` RGB images captured by SPAGHETTI-1.
- **Objective**: Multi-class image classification into **10 classes** (`0`–`9`).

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
