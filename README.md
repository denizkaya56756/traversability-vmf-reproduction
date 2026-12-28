# Few-Shot Language-Prior Adaptation for Visual Traversability: Reproduction & Concentration-Transfer Ablation

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/denizkaya56756/traversability-vmf-reproduction/blob/main/notebooks/colab_pipeline.ipynb)
[![Open Custom-Photos Notebook in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/denizkaya56756/traversability-vmf-reproduction/blob/feat/custom-photo-training/notebooks/colab_custom_photos.ipynb) *(branch: `feat/custom-photo-training`)*

**CMP 728 Robot Learning — Track B (Research Reproduction & Controlled Ablation)**  
**Author:** Deniz Kaya

From-scratch PyTorch implementation, scoped low-annotation reproduction (**Experiment A**), and controlled entropy-based concentration-transfer ablation (**Experiment B**) of:

> S. Schwaiger, D. Seyser, A. Scherl, Z. Ajanović, W. Wöber, and G. Steinbauer-Wagner,  
> *"From Language Priors to Field Adaptation: Preference Learning for Traversability Estimation,"* `arXiv:2610.02974`, 2026.

---

## Overview

1. **Frozen VLM Feature Extraction (`src/vlm/cache_features.py`):**
   - Uses [`SimonSchwaiger/resireg_mini`](https://huggingface.co/SimonSchwaiger/resireg_mini) (25M-parameter EUPE ViT-S + SigLIP 2 language head, 512-D embeddings) in FP32 with **ReSiReg-Lite feature reconstruction disabled** (`apply_resireg_lite=False`, per §IV of `arXiv:2610.02974`).
   - Bilinearly upsamples dense patch maps to pixel coordinates `(x, y)` on modified **WayFAST** images annotated with **W-RIZZ** pairwise relative preferences (`19,872` train comparisons across `13,248` images; `4,965` validation comparisons across `3,310` images).
   - Samples unlabeled patch embeddings strictly from training frames for unsupervised concentration transfer.

2. **Stage 1 — Language-Prior Pretraining (`data/language_prior/`, `src/models/spherical_kmeans.py`):**
   - Deterministic, acyclic commonsense outdoor vocabulary of **73 terrain/obstacle descriptions** and **307 relative comparisons** (`300` strict inequalities + `7` ties), matching Table III (*tiny* vocabulary) of the anchor paper.
   - Fits **spherical $k$-means** ($K = 16$) on the 73 normalized concept vectors to anchor $\mu_k \in \mathbb{S}^{511}$, freezes $\mu_k$, and trains utilities $t_k \in (0, 1)$ and text concentration $\kappa_{\text{text}}$ under $\mathcal{L}_{\text{RIZZ}}$ (`margin = 0.5`).

3. **Stage 1.5 — Unsupervised Entropy-Based Concentration Transfer (`src/models/entropy_transfer.py`):**
   - Uses monotonic bisection to find $\kappa_{\text{img}}$ matching mean responsibility entropy between unlabeled deployment-domain patches and language concepts:
     $$\mathbb{E}_x H(\pi(x; \kappa_{\text{img}})) = \mathbb{E}_i H(\pi(e_i; \kappa_{\text{text}}))$$

4. **Stage 2 — Controlled Experiments A & B (`src/training/trainer.py`, `run_reproduction.py`):**
   - **Experiment A (Sample-Efficiency Reproduction):** Compares language-prior initialized vMF prototypes against randomly initialized vMF prototypes across nested disjoint image-pair budgets (`4, 8, 16, 32, 64, 128, 13248` images = `6, 12, 24, 48, 96, 192, 19872` comparisons) over 5 matched random seeds with EMA ($\beta = 0.99$), using standard shuffled `epoch_pass` epochs by default (`ceil(N_comps / 64)` steps/epoch capped at `2,000`; configurable via `--iteration-schedule epoch_pass|fixed_iters`).
   - **Experiment B (Main Contribution — Concentration-Transfer Ablation):** Compares **Transfer Enabled ($\kappa_{\text{img}}$)** vs. **Transfer Disabled (unadjusted $\kappa_{\text{text}}$)** holding the Stage 1 prototype bank, nested subsets, minibatch streams, optimizer settings, and seeds identical, with the pre-registered hypothesis evaluated at **`{16, 32, 64}` images (`{24, 48, 96}` human preference comparisons)** on $\text{HDR}_{0.25}$.

---

## Quickstart

### Option A: Google Colab GPU (Recommended)
Click the **Open in Colab** badge at the top of this README to open `notebooks/colab_pipeline.ipynb`. It mounts Google Drive, downloads WayFAST (~4.4 GB) + W-RIZZ CSVs once, saves the ~235 MB FP32 feature cache to `MyDrive/Robot Learning Project/vmf_reproduction/cache`, and executes the full 5-seed suite.

### Option B: Command Line (Local GPU or Cached Features)

```bash
pip install -r requirements.txt

# 1. Download WayFAST RGB archive (~4.4 GB) and W-RIZZ train/valid CSVs
python scripts/download_wayfast.py --target-dir data/wayfast

# 2. One-time frozen ReSiReg Mini feature extraction (~235 MB cache)
python scripts/extract_wayfast_cache.py --config configs/wayfast_ablation.yaml --device cuda

# 3. Single-command reproduction & ablation suite (Proposal Sec. 9)
python run_reproduction.py --config configs/wayfast_ablation.yaml --seeds 5 --device cuda

# 4. Worked Example: Dense traversability maps on your own photos across both conditions
python scripts/evaluate_worked_examples.py \
    --checkpoints-dir outputs/wayfast_ablation/checkpoints \
    --images-dir data/example_photos \
    --output-dir outputs/wayfast_ablation/worked_examples \
    --budget 32 \
    --device cuda
```

### Adapting on Your Own Annotated Photos (15–25 Images, Branch `feat/custom-photo-training`)

This workflow lives on the standalone branch **`feat/custom-photo-training`** (kept separate from `main`):

```bash
# Clone the branch directly
git clone -b feat/custom-photo-training https://github.com/denizkaya56756/traversability-vmf-reproduction.git

# Or switch from an existing clone
git fetch origin && git checkout feat/custom-photo-training
```

1. **Annotate locally (zero upload):** Open `tools/custom_photo_annotator.html` in any browser (or use the standalone annotator artifact), select your 17–20 photos (e.g., `example_photos/`), keep the disjoint Train/Valid split (`0 overlap`), click **4–6 preference pairs per row** (`1`/`A` P1 easier, `0`/`S`/`Space` tie, `2`/`D` P2 easier), and export **`train_labels.csv`** and **`valid_labels.csv`**.
2. **Validate, cache features, train, and evaluate in one command** (or click the **Open Custom-Photos Notebook in Colab** badge at the top of this README to run `notebooks/colab_custom_photos.ipynb`):

```bash
python scripts/run_custom_photos.py \
    --images-dir "/content/drive/MyDrive/Robot Learning Project/example_photos" \
    --train-csv "/content/drive/MyDrive/Robot Learning Project/custom_annotations/train_labels.csv" \
    --valid-csv "/content/drive/MyDrive/Robot Learning Project/custom_annotations/valid_labels.csv" \
    --cache-dir "/content/drive/MyDrive/Robot Learning Project/custom_annotations/cache" \
    --output-dir "/content/drive/MyDrive/Robot Learning Project/custom_annotations/outputs" \
    --seeds 5 --device cuda
```

This verifies zero train/validation image overlap, extracts EXIF-corrected frozen ReSiReg Mini features (`256` unlabeled train patches/image for Stage 1.5 bisection), runs the `epoch_pass` Stage 2 suite across auto-computed nested budgets (e.g., `[4, 8, 14]` for 7 train pairs), and renders dense traversability maps on the held-out validation photos.

### Running Unit Tests

```bash
pytest -q
```

---

## Repository Structure

```text
├── configs/
│   ├── custom_photos.yaml              # Settings for 15-25 custom self-annotated photos
│   ├── language_prior.yaml             # Stage 1 hyperparameters & vocabulary paths
│   └── wayfast_ablation.yaml           # Stage 2 budgets, seeds, and ablation settings
├── data/language_prior/
│   ├── concepts_73.json                # 73 tiered outdoor terrain/obstacle descriptions
│   └── comparisons_307.csv             # 300 inequality + 7 equality pairwise rules
├── docs/
│   └── related_work_notes.md           # Report discussion & BibTeX (TravSUITE, TerraFormer)
├── notebooks/
│   ├── colab_custom_photos.ipynb       # Turnkey Colab runner for feat/custom-photo-training
│   └── colab_pipeline.ipynb            # Turnkey Colab T4 extraction + suite + custom photo demo
├── scripts/
│   ├── build_language_prior.py         # Deterministic builder & DAG cycle verifier for prior
│   ├── download_wayfast.py             # Automated UIUC Box downloader for WayFAST + W-RIZZ CSVs
│   ├── extract_wayfast_cache.py        # Standalone ReSiReg Mini feature caching CLI
│   ├── evaluate_worked_examples.py     # Dense traversability maps on custom photos (both conditions)
│   └── run_custom_photos.py            # End-to-end validator, cache, train & eval CLI for custom photos
├── src/
│   ├── data/                           # W-RIZZ CSV parser & nested disjoint subset sampler
│   ├── vlm/                            # Frozen ReSiReg Mini inference & pixel-coordinate sampler
│   ├── models/                         # Spherical k-means, vMF prototype head + EMA, entropy bisection
│   ├── training/                       # L_RIZZ loss & Stage 1 / Stage 2 training loops
│   └── evaluation/                     # HDR_tau, paired stats, failure taxonomy, plots, worked examples
├── tests/                              # Unit & end-to-end pipeline verification tests
├── tools/
│   └── custom_photo_annotator.html     # Portable offline click-to-annotate W-RIZZ CSV builder
└── run_reproduction.py                 # Main single-command reproduction CLI
```
