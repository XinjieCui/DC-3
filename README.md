
 DC3 (DiverseCalib) — Density-Constrained Coreset Calibration for PTQ

This repository provides **DC3 (DiverseCalib)** and baseline calibration-set selectors for **post-training quantization (PTQ)**.  
It outputs a **calibration list file** (`.txt`, one sample per line) that can be plugged into different PTQ pipelines for accurate quantization with limited data.

## What's included

- `embed.py`: Extract embeddings for a candidate pool (e.g., from ViT, CLIP).
- `dc3_select.py`: DC3 (DiverseCalib) selection, using density-aware farthest-first.
- `kmeans_select.py`, `density_select.py`, `balanced_random_select.py`: Baseline selection methods (K-means, density, random).
- `utils.py`: Shared utility functions for selection.

## Installation

First, clone this repository and install the dependencies:

```bash
pip install -r requirements.txt
````

## Data

This repo does **not** provide ImageNet data. You will need to download and prepare the ImageNet dataset or any other dataset of your choice following the dataset’s licensing terms.

## Quick Start: From Pool to Calibration List

### 1) Prepare the Candidate Pool

Create a CSV file (`manifest.csv`) that lists the paths or indices of your candidate samples (e.g., images). For example:

* `manifest.csv`: columns `path` (and optionally `label` for class-balanced baselines).

### 2) Extract Embeddings

Use your favorite feature extractor (e.g., ViT, CLIP) to extract embeddings from your candidate pool. Here’s how you can do it:

```bash
python embed.py \
  --manifest manifest.csv \
  --out emb.npy \
  --model deit_small_patch16_224 \
  --device cuda --batch-size 128
```

This will generate the embeddings (`emb.npy`), one for each sample in the pool.

### 3) Generate Calibration List

Now, you can use the **DC3 selector** (or any other baseline selector) to generate a calibration list, which will be used during PTQ. For example, to use DC3 (DiverseCalib):

```bash
python dc3_select.py \
  --manifest manifest.csv \
  --emb emb.npy \
  --K 32 --seed 0 \
  --out calib_list_K32_seed0.txt
```

You can also run other baseline methods:

* **K-Means**:

```bash
python kmeans_select.py --manifest manifest.csv --emb emb.npy --K 32 --seed 0 --out calib_list.txt
```

* **Density-based Selection**:

```bash
python density_select.py --manifest manifest.csv --emb emb.npy --K 32 --seed 0 --out calib_list.txt
```

* **Balanced Random Selection**:

```bash
python balanced_random_select.py --manifest manifest.csv --K 32 --seed 0 --out calib_list.txt
```

### 4) Integrate Calibration List into PTQ

Once you’ve generated the calibration list, you can use it in any PTQ pipeline by specifying it with the `--calib-list` argument.

Example:

```bash
python test_quant.py \
  --model deit_small --config ./configs/4bit/best.py --dataset /path/to/ILSVRC/Data/CLS-LOC \
  --w_bit 4 --a_bit 4 --seed 0 --calibrate --calib-list "calib_list_K32_seed0.txt" \
  --reconstruct-mlp --optimize
```

## Reproducibility

The default hyperparameters used for DC3 (DiverseCalib) in the paper:

* kNN `k=32`, optional random projection dim `32`
* Weight clipping `w_min=0.05`, `w_max=20.0`
* Soft trimming: `q=0.05`, `gamma=0.2`
* Beta schedule: cosine decay `1.0 -> 0.0`
* Initialization: `random_dense` with top-p `0.02`
* Seed: 0–4

You can modify these values through the command-line arguments.

## Citation

If you use this code in your research, please cite our paper (update the citation when the paper is finalized). You can find the citation in `CITATION.cff`.

