# PRISM-BDA: From Pixels to Individual Buildings for Urban Earthquake Damage Assessment

Official code repository for **PRISM-BDA** (*Pre-event Roof Instance Separation Model for Building Damage Assessment*), a single-pass building-level framework for very-high-resolution (VHR) bitemporal optical earthquake damage mapping.

![PRISM-BDA Architecture](docs/architecture.png)

## Overview

In dense earthquake-affected cities where apartment blocks and row houses share party walls, pixel-centric change-detection models can achieve nearly identical pixel-level localization F1 (>90%) while merging adjoining buildings into large connected blobs and missing the majority of damaged structures—a gap we term the **pixel-level illusion**.

**PRISM-BDA** resolves this within a shared bitemporal feature representation (VMamba-Tiny, ConvNeXt-V2-Tiny, or Swin-Tiny):

1. **Contact-Seam Roof Separation**: Predicts building foreground and inter-roof contact seams from the pre-event image alone and applies marker-controlled watershed to split touching roofs into individual building masks.
2. **Exclusive-Ring Readout & Logit-Adjusted Classification**: Aggregates bitemporal features inside each separated roof and within a neighbor-excluded exterior ring via gated fusion, supervised with prior-based logit adjustment ($\tau_{\mathrm{LA}} = 0.5$) for extreme class imbalance.
3. **Pre-Disaster Localization Replay**: Anchors the shared encoder via pre-disaster building localization pretraining (`xBD-Pre`) and split-backward localization replay ($\lambda_{\mathrm{replay}} = 0.35$) during single-event fine-tuning to curb cross-country localization forgetting.
4. **Four-Tier Building-Level Evaluation**: Jointly reports pixel reference scores alongside Layer 1 instance localization, Layer 2 oracle GT classification, Layer 3 matched-building classification, and Layer 4 end-to-end scene-level BDA (`Inst xView2`).

---

## Key Benchmark Results

Paired pixel- and building-level evaluation across in-domain (`BRIGHT-Opt`, 193 test tiles), cross-city/cross-source (`Nurdagi`, 114 unseen tiles), and cross-country aerial (`Noto`, 100 tiles) benchmarks (fixed probability threshold `0.50`; `PRISM-BDA` reports mean ± SD across three random seeds):

| Method (Schedule) | Setup | BRIGHT-Opt<br>Pixel Loc / Inst Loc / **Inst xView2** | Nurdagi<br>Pixel Loc / Inst Loc / **Inst xView2** | Noto<br>Pixel Loc / Inst Loc / **Inst xView2** |
| :--- | :---: | :---: | :---: | :---: |
| ChangeOS-R50 (80 ep) | ImageNet | 90.09 / 48.76 / **33.67** | 65.36 / 20.75 / **14.19** | 42.68 / 7.16 / **2.15** |
| DamFormer-PVTv2-B2 (80 ep) | ImageNet | 90.21 / 45.86 / **33.59** | 70.47 / 34.08 / **18.13** | 65.30 / 14.56 / **4.37** |
| MambaBDA-Tiny (80 ep) | ImageNet | 90.60 / 52.38 / **36.85** | 67.95 / 32.16 / **22.40** | 65.38 / 17.12 / **5.76** |
| **PRISM-BDA (ImageNet, 45 ep)** | ImageNet | 90.09 / 74.21 / **58.56 ± 1.54** | 63.49 / 38.69 / **29.87 ± 1.51** | 58.86 / 21.36 / **8.17 ± 0.58** |
| MambaBDA-Tiny (+Replay, 45 ep) | xBD-Pre | 90.74 / 49.72 / **38.76** | 66.16 / 28.20 / **21.53** | 71.97 / 27.79 / **10.69** |
| **PRISM-BDA (45 ep)** | xBD-Pre | 90.72 / 74.83 / **60.02 ± 0.07** | 62.52 / 39.84 / **32.18 ± 0.34** | 73.52 / 47.83 / **21.53 ± 2.17** |
| **PRISM-BDA (active ring, 45 ep)** | xBD-Pre | 90.68 / 75.05 / **60.45** | 62.72 / 40.43 / **32.71** | 73.72 / 47.55 / **21.88** |

---

## Repository Structure

> **Note on Data**: This repository releases **code, frozen spatial split manifests, evaluators, and figure scripts only**. No third-party satellite/aerial imagery or raw benchmark datasets are redistributed here. See [DATA_PREPARATION.md](DATA_PREPARATION.md) for official public dataset links and expected directory layout.

```text
PRISM-BDA/
├── README.md
├── DATA_PREPARATION.md                         # Public data sources & expected folder layout
├── LICENSE                                     # MIT License
├── requirements.txt                            # Python dependencies
├── patches/
│   └── changemamba_vmamba_checkpoint.patch     # PyTorch 2.x non-reentrant checkpoint fix for VMamba
├── splits/                                     # Frozen zero-leakage spatial split manifests (CSV/JSON)
│   ├── bright_turkey_spatial_splits.csv        # 946 tiles (661 train / 92 val-buffer / 193 test)
│   ├── turkey_nurdagi_eval.csv                 # 114 unseen cross-source test tiles
│   ├── japan_noto_clean_eval.csv               # 100 cross-country aerial test tiles
│   └── splits_summary_report.json
├── src/
│   ├── data/
│   │   ├── unified_bda_dataset.py              # Unified bitemporal loader + contact-seam target builder
│   │   └── xbd_pre_dataset.py                  # Pre-disaster xBD localization dataset (pre_disaster only)
│   ├── metrics/
│   │   └── four_tier_evaluator.py              # Dataset-level L1/L2/L3/L4 + pixel reference evaluator
│   └── models/
│       ├── backbones.py                        # Unified VMamba-Tiny / ConvNeXt-V2-Tiny / Swin-Tiny wrapper
│       ├── external_baselines.py               # ChangeOS-R50 & DamFormer-PVTv2-B2 baselines
│       ├── losses.py                           # Foreground, contact-seam, logit-adjusted & auxiliary losses
│       ├── prism_bda.py                        # PRISM-BDA & MambaBDA-Tiny models
│       ├── prism_heads.py                      # Contact-seam head, exclusive-ring readout & parallax ablation
│       └── watershed_utils.py                  # Marker-controlled watershed instance separation
├── scripts/
│   ├── generate_spatial_splits.py              # Contiguous zero-leakage split generator
│   ├── pretrain_xbd_loc.py                     # Stage-0 xBD pre-disaster localization pretraining
│   ├── train_and_eval.py                       # Unified training & 3-domain four-tier evaluation CLI
│   ├── evaluate_predictions.py                 # Standalone offline four-tier evaluator CLI
│   ├── benchmark_efficiency.py                 # GPU forward + end-to-end CPU watershed latency benchmark
│   ├── run_p0_exact_table4_eval.py             # Controlled Table 4 diagnostic evaluations
│   ├── run_p0_zero_train_audits.py             # Zero-training forced-zero gate & logit-adjustment audits
│   └── run_stage_a_full_diagnostics.py         # Unsupervised parallax shift & multi-model diagnostics
├── figure_scripts/                             # Publication figure scripts (Figs. 1-11 & Figs. S1-S2)
└── tests/
    └── verify_pipeline_and_hardware.py         # Dataset & GPU pipeline smoke verification
```

---

## Installation

### 1. Python Environment

Tested with **Python 3.12**, **PyTorch 2.x (CUDA)**, and a single 24 GB GPU (NVIDIA RTX 4090 D):

```bash
conda create -n prism_bda python=3.12 -y
conda activate prism_bda

# Install PyTorch matching your CUDA toolkit (example: CUDA 12.4+)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install project dependencies
pip install -r requirements.txt
```

### 2. VMamba / ChangeMamba Dependency (for `vmamba_tiny` & `mambabda_tiny`)

If running `VMamba-Tiny` backbones or `MambaBDA-Tiny` baselines (not required for `Swin-Tiny`, `ConvNeXt-V2-Tiny`, `ChangeOS-R50`, or `DamFormer-PVTv2-B2`), clone upstream [ChangeMamba](https://github.com/ChenHongruixuan/ChangeMamba) into `third_party/ChangeMamba`, apply our minimal PyTorch 2.x gradient-checkpoint patch, and compile the `selective_scan` CUDA kernel:

```bash
mkdir -p third_party
git clone https://github.com/ChenHongruixuan/ChangeMamba.git third_party/ChangeMamba
cd third_party/ChangeMamba
git checkout 9ce9cec
git apply ../../patches/changemamba_vmamba_checkpoint.patch

cd kernels/selective_scan
pip install --no-build-isolation .
cd ../../../..
```

Download the ImageNet-1K pretrained `vssm_tiny_0230_ckpt_epoch_262.pth` checkpoint from [VMamba](https://github.com/MzeroMiko/VMamba) and place it at `weights/vssm_tiny_0230_ckpt_epoch_262.pth`.

---

## Data Preparation

All source optical imagery datasets are publicly available from their original providers (**BRIGHT**, **xBD**, **Vantor Open Data [formerly Maxar Open Data]**, **Vescovo et al. (2025)**, **G-Spatial Information Center**, and **Geospatial Information Authority of Japan [GSI]**).

Please follow [DATA_PREPARATION.md](DATA_PREPARATION.md) to organize the datasets under `./datasets/benchmarks/` and `./datasets/xBD_Pre/` (or pass custom paths via `--dataset-root` and `--xbd-root`).

---

## Usage

### 1. Stage-0 Pre-Disaster Localization Pretraining (`xBD-Pre`)

```bash
python scripts/pretrain_xbd_loc.py \
  --xbd-root datasets/xBD_Pre \
  --target-dataset-root datasets/benchmarks \
  --splits-dir splits \
  --vmamba-ckpt weights/vssm_tiny_0230_ckpt_epoch_262.pth \
  --epochs 20 \
  --batch-size 8 \
  --lr-backbone 7.5e-5 \
  --lr-head 1.5e-4 \
  --output-dir outputs/stage0_xbd_loc_vmamba_tiny
```

### 2. Training & Three-Domain Evaluation

**PRISM-BDA (Full: xBD-Pre + Split-Backward Replay + Logit Adjustment, 45 epochs):**

```bash
python scripts/train_and_eval.py \
  --arch prism_vmamba_tiny \
  --dataset-root datasets/benchmarks \
  --splits-dir splits \
  --disable-parallax \
  --gated-exterior-ring \
  --la-tau 0.5 \
  --epochs 45 \
  --proposal-start-ratio 0.55 \
  --batch-size 4 \
  --grad-accum 2 \
  --lr-head 1.5e-4 \
  --lr-backbone 4e-5 \
  --init-loc-ckpt outputs/stage0_xbd_loc_vmamba_tiny/best_xbd_loc.pt \
  --xbd-replay-root datasets/xBD_Pre \
  --xbd-replay-weight 0.35 \
  --xbd-replay-batch-size 4 \
  --seed 42 \
  --output-dir outputs/prism_bda_seed42
```

**PRISM-BDA (Active Exterior Ring: $\alpha_0 = 0.1$, no weight decay on $\boldsymbol{\alpha}$):**

Add `--ctx-alpha-init 0.1 --no-wd-ctx-alpha` to the command above.

**PRISM-BDA (ImageNet-initialized, 45 epochs):**

Omit `--init-loc-ckpt` and `--xbd-replay-root`, and set `--lr-backbone 7.5e-5`.

**Matched Pretraining-and-Replay Baseline (`MambaBDA-Tiny (+Replay)`):**

```bash
python scripts/train_and_eval.py \
  --arch mambabda_tiny \
  --dataset-root datasets/benchmarks \
  --splits-dir splits \
  --epochs 45 \
  --batch-size 4 \
  --grad-accum 2 \
  --lr-head 1.5e-4 \
  --lr-backbone 4e-5 \
  --init-loc-ckpt outputs/stage0_xbd_loc_vmamba_tiny/best_xbd_loc.pt \
  --xbd-replay-root datasets/xBD_Pre \
  --xbd-replay-weight 0.35 \
  --xbd-replay-batch-size 4 \
  --seed 42 \
  --output-dir outputs/mambabda_tiny_replay
```

Other supported `--arch` options: `changeos_r50`, `damformer_pvtv2_b2`, `prism_convnextv2_tiny`, `prism_swin_tiny`.

### 3. Standalone Four-Tier Offline Evaluation

Evaluate any model's predicted building masks and class labels (`inst_map/{sample_id}.{npy,tif}` and `inst_cls/{sample_id}.json`):

```bash
python scripts/evaluate_predictions.py \
  --subset-dir datasets/benchmarks/BRIGHT_Turkey \
  --split-csv splits/bright_turkey_spatial_splits.csv \
  --pred-dir outputs/demo_preds \
  --output-json outputs/eval_report.json
```

### 4. Controlled Diagnostics & Latency Benchmarking

- **Controlled Table 4 diagnostics** (fixed-foreground watershed vs. connected components, shared-mask classifier comparisons, exterior-ring variants): `python scripts/run_p0_exact_table4_eval.py`
- **Zero-training audits** (forced $\boldsymbol{\alpha} = \mathbf{0}$ gate check and single-factor logit-adjustment calibration): `python scripts/run_p0_zero_train_audits.py`
- **GPU forward & end-to-end CPU watershed latency benchmark**: `python scripts/benchmark_efficiency.py`

---

## Acknowledgments

We thank the providers of the publicly released **BRIGHT**, **xBD**, **Vantor Open Data (formerly Maxar Open Data)**, **Vescovo et al. (2025)**, **G-Spatial Information Center**, and **Geospatial Information Authority of Japan (GSI)** datasets, as well as the authors of **ChangeMamba** and **VMamba** for their open-source implementations.

## License

This project is released under the [MIT License](LICENSE). Third-party datasets and external backbones remain subject to their respective original licenses.
