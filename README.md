# noisy-star-image-classifier

Multi-class image classification of noisy 256×256 astronomical telescope imagery for the **Mission: Flying SPAGHETTI** Kaggle challenge (ANNDL).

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

## Project Structure

```text
noisy-star-image-classifier/
├── data/                               # Raw and processed datasets (gitignored)
├── models/                             # Saved model weights/checkpoints (gitignored)
├── notebooks/                          # Jupyter notebooks for exploration & visualization
├── scripts/                            # Entry-point scripts (train.py, evaluate.py)
├── src/
│   └── noisy_star_image_classifier/    # Core reusable package
│       ├── __init__.py
│       ├── dataset.py                  # Data loaders & image transforms
│       ├── model.py                    # CNN / Vision Transformer architectures
│       └── utils.py                    # Metrics, logging, helper functions
├── pyproject.toml
└── README.md
```
