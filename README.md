# NA-CIDNet: Noise-Aware Spatially-Adaptive HVI Network for Low-Light Image Enhancement

[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D1.10-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official PyTorch implementation of **"Noise-Aware Spatially-Adaptive HVI Network for Low-Light Image Enhancement"** (*NA-CIDNet*).

> **Overview:** Low-light image enhancement in the Horizontal/Vertical–Intensity (HVI) color space suffers from an inherent **forward–inverse ($1/C_k$) SNR contradiction** under spatially non-uniform illumination and **symmetric cross-branch chroma noise leakage** in extreme darkness. **NA-CIDNet** resolves these coupled bottlenecks atop HVI-CIDNet while adding only **+5,292 parameters (+0.27%, 1.981M total)** and **+0.049 GMACs (+0.60%, 8.228 GMACs at $256\times256$)**.

<p align="center">
  <img src="assets/architecture.png" alt="NA-CIDNet Architecture" width="96%"/>
</p>

---

## Key Contributions

1. **Spatially-Adaptive HVI Collapse (`SA-HVI`, `models/sa_hvi.py`)**: Predicts a differentiable, bounded pixel-wise collapse exponent map $p(x) \in [0.15, 1.0]$ shared between `HVIT` and `PHVIT`, paired with an FP32-safe leaky straight-through clamping formulation (`STE-clamp`) to prevent dead-clamp all-black collapse under mixed-precision (AMP) training.
2. **Heteroscedastic Noise-Guided Chrominance Denoising (`HNCD` & `NM-CDL`, `models/noise_estimator.py`, `models/snr_lca.py`)**: Estimates a normalized spatial noise map $\hat{\sigma}(x) \in (0, 1)$ from a generalized gamma-aware Poisson–Gaussian physical prior with zero-initialized local residual refinement—without ground-truth noise labels—driving a dedicated Noise-Modulated Color Denoise Layer strictly inside the HV chrominance branch.
3. **SNR-Gated Asymmetric Cross-Branch Interaction (`SNR-GCI`, `models/snr_lca.py`)**: Uses a continuous exponential confidence gate $M_{\mathrm{snr},l}(x)=\exp(-\eta_l \hat{\sigma}_l(x))$ to suppress noisy `HV → I` leakage while strengthening clean `I → HV` structural guidance in low-SNR dark regions.
4. **Inverse-Collapse-Weighted Loss (`ICW-Loss`, `losses/icw_loss.py`)**: Applies bounded, stop-gradient, mean-normalized sensitivity weighting $w_{\mathrm{icw}}(x)=1/(C_{p(x)}(I_{\mathrm{gt}}(x))+\tau)$ ($\tau=0.2$) directly to pre-PHVIT chrominance predictions alongside total-variation smoothness regularization on $p(x)$.

---

## Main Results

### 1. Extreme Illumination & Real-World Unpaired Generalization

| Method | Params (M) | SICE Mean PSNR↑ | SICE Mean SSIM↑ | SID PSNR↑ | SID SSIM↑ | Unpaired 5-Set NIQE↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| HVI-CIDNet (CVPR 2025) | 1.88 | 13.435 | 0.6420 | 22.904 | 0.6760 | 3.523 |
| HVI-CIDNet+ (TCSVT 2026) | 300.88 | 14.450 | 0.6540 | 23.482 | 0.6910 | 3.467 |
| **NA-CIDNet (Ours, Std)** | **1.98** | 14.246 | 0.6892 | 22.088 | 0.6759 | **3.459** |
| **NA-CIDNet (Ours, GT-Mean)** | **1.98** | **14.856** | **0.6936** | **23.604** | **0.6928** | **3.459** |

- **SICE** (1,178 images: `SICE-Grad` 589 + `SICE-Mix` 589): beats HVI-CIDNet by **+0.811 dB PSNR / +0.0472 SSIM** even in strict Standard mode (`14.508 / 0.6983` on Grad, `13.984 / 0.6801` on Mix).
- **SID Sony-Total-Dark** (598 test images at $2128\times1424$): achieves **23.604 dB GT-Mean PSNR (+0.700 dB)** and **0.6928 SSIM** over HVI-CIDNet.
- **Unpaired Real-World Benchmarks** (LIME, DICM, MEF, NPE, VV; 128 images): achieves **3.459 mean NIQE** (`57.419` MUSIQ, `0.4374` CLIP-IQA) using the `LOLv2-Synthetic` checkpoint.

### 2. Paired LOL Benchmarks

| Dataset | Config | Epochs | Eval $\alpha_s$ | PSNR\_Std↑ | SSIM\_Std↑ | PSNR\_GTm↑ | SSIM\_GTm↑ | LPIPS↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LOLv1** | `configs/full_lolv1.yaml` | 600 | 1.3 | 24.430 | 0.8600 | 27.661 | 0.8730 | 0.1227 |
| **LOLv1** | `configs/full_lolv1.yaml` | 600 | 1.0 | 23.883 | 0.8450 | 26.639 | 0.8581 | 0.1397 |
| **LOLv2-Real** | `configs/full_lolv2_real.yaml` | 300 | 1.0 | 20.829 | 0.8264 | 27.100 | 0.8565 | 0.2325 |
| **LOLv2-Synthetic** | `configs/full_lolv2_syn.yaml` | 200 | 1.0 | **25.600** | **0.9318** | **29.149** | **0.9419** | **0.0571** |

### 3. Controlled 8-Variant Ablation on LOLv1 (150 Epochs, $256\times256$, Seed 42, $\alpha_s=1.0$)

| ID | Config | Params (M) | GMACs@256 | T4 Latency (ms) | PSNR\_Std↑ | SSIM\_Std↑ | PSNR\_GTm↑ | LPIPS↓ |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `exp0` | Baseline HVI-CIDNet | 1.9756 | 8.179 | 21.60 | 22.221 | 0.8076 | 25.331 | 0.2151 |
| `exp1` | + SA-HVI only | 1.9761 | 8.187 | 29.70 | 21.880 | 0.8115 | 25.137 | 0.2107 |
| `exp2` | + HNCD (Est. + NM-CDL) | 1.9788 | 8.220 | 24.29 | 21.977 | 0.8089 | 25.250 | 0.2255 |
| `exp3` | + SNR-GCI only | 1.9777 | 8.214 | 22.84 | 22.094 | 0.8119 | 25.343 | 0.2131 |
| `exp4` | + SA-HVI + HNCD + SNR-GCI | 1.9809 | 8.228 | 25.16 | 22.634 | 0.8088 | 25.169 | 0.2342 |
| `exp5` | **Full NA-CIDNet (Hybrid)** | **1.9809** | **8.228** | **25.05** | **22.716** | 0.8088 | **25.636** | 0.2308 |
| `exp6` | Full w/ Pure-CNN Noise Est. | 1.9809 | 8.230 | 25.04 | 22.367 | **0.8167** | 25.556 | **0.2016** |
| `exp7` | Full w/ Pure-Physics Noise Est. | 1.9803 | 8.192 | 24.86 | 22.096 | 0.8089 | 25.223 | 0.2206 |

### 4. End-to-End Physical Interpretability (Zero Mask Supervision)

Without ground-truth exposure or noise masks, NA-CIDNet spontaneously adapts $p(x)$, $\hat{\sigma}(x)$, and $M_{\mathrm{snr}}(x)$ across moderate darkness (`LOLv1`), mixed over/under-exposure (`SICE-Grad`/`Mix`, spanning $p(x)\in[0.32, 0.93]$), and extreme 0.04 s total darkness (`SID`):

<p align="center">
  <img src="assets/physical_maps.png" alt="Physical Interpretability Maps" width="96%"/>
</p>

---

## Repository Structure

```text
NA-CIDNet/
├── assets/                   # Architecture & physical-interpretability preview figures
├── configs/                  # 14 reproducible YAML configs (8 ablations + 6 full benchmarks)
├── data/                     # Paired & unpaired dataset loaders (LOLv1/v2, SICE, SID, Unpaired)
├── engine/                   # Trainer (BF16/FP16 AMP, atomic resume), evaluator (tiled eval), checkpoints
├── losses/                   # Composite RGB/HVI loss + bounded ICW-Loss & TV smoothness
├── models/                   # NA-CIDNet backbone, SA-HVI, HNCD estimator, NM-CDL, SNR-GCI
├── tests/                    # 6-test automated verification suite (stability, bijection, resume, dead-clamp)
├── tools/                    # CLI entry points for training, evaluation, map visualization, ExDark & LaTeX
├── requirements.txt
└── LICENSE
```

> **Note on Checkpoints & Datasets:** Pretrained `.pth` model weights and benchmark datasets are intentionally excluded from this repository to keep version control lightweight. All experiments can be reproduced directly from the provided `configs/*.yaml` files.

---

## Installation

```bash
git clone https://github.com/<your-username>/NA-CIDNet.git
cd NA-CIDNet

# Recommended: Python 3.8+ with PyTorch (CUDA)
pip install -r requirements.txt
```

Verify installation and numerical stability immediately (runs on CPU or GPU with synthetic data, zero datasets required):

```bash
python tests/test_suite.py
```

---

## Dataset Preparation

Download the publicly available benchmarks from their original sources and organize them under `./datasets/` (or override paths via `--train_low`, `--train_high`, `--val_low`, `--val_high`):

```text
datasets/
├── LOLv1/
│   ├── our485/{low,high}/
│   └── eval15/{low,high}/
├── LOLv2/
│   ├── Real_captured/{Train,Test}/{Low,Normal}/
│   └── Synthetic/{Train,Test}/{Low,Normal}/
├── SICE/
│   ├── Dataset/{train,label}/
│   ├── SICE_Grad/
│   ├── SICE_Mix/
│   └── SICE_Reshape/
├── SID/
│   ├── train/{low,high}/
│   ├── eval/{low,high}/
│   └── test/{low,high}/
├── Unpaired/
│   └── {LIME,DICM,MEF,NPE,VV}/
└── ExDark/                   # Optional: generated via tools/prepare_exdark_yolo.py
    ├── images/val/
    ├── labels/val/
    └── exdark.yaml
```

*(For SICE training alignment with `SICE_Reshape`, pre-scale high-resolution SICE training pairs while preserving aspect ratio to a maximum side of 900 px.)*

---

## Usage

### 1. Training (with Automatic Atomic Resume)

```bash
# Full benchmarks (exact schedules reported in the paper)
python tools/train.py --config configs/full_lolv1.yaml          --out_dir runs/full_lolv1
python tools/train.py --config configs/full_lolv2_real.yaml     --out_dir runs/full_lolv2_real
python tools/train.py --config configs/full_lolv2_syn.yaml      --out_dir runs/full_lolv2_syn
python tools/train.py --config configs/full_sice.yaml           --out_dir runs/full_sice
python tools/train.py --config configs/full_sid_total_dark.yaml --out_dir runs/full_sid_total_dark

# Controlled 8-variant ablation on LOLv1 (exp0 through exp7)
python tools/train.py --config configs/exp0_baseline_cidnet.yaml --out_dir runs/ablation/exp0
python tools/train.py --config configs/exp5_full_na_cidnet.yaml  --out_dir runs/ablation/exp5
```

Interrupted runs resume automatically from `last.pth` (including optimizer, cosine scheduler, AMP scaler, and RNG states). Pass `--no_resume` to start fresh or override `--epochs`, `--batch_size`, `--crop_size`, `--train_low`, etc. directly from the CLI.

### 2. Evaluation (Paired & Unpaired)

```bash
# Paired evaluation (reports Standard & GT-Mean PSNR/SSIM, LPIPS, Params, GMACs, Latency)
python tools/eval.py \
  --config configs/full_lolv1.yaml \
  --ckpt runs/full_lolv1/best.pth \
  --mode paired \
  --low_dir ./datasets/LOLv1/eval15/low \
  --high_dir ./datasets/LOLv1/eval15/high \
  --alpha_s 1.3 \
  --lpips \
  --out_json eval_outputs/lolv1_eval.json \
  --save_imgs eval_outputs/lolv1_imgs

# Unpaired evaluation (NIQE, MUSIQ, CLIP-IQA via pyiqa)
python tools/eval.py \
  --config configs/full_lolv2_syn.yaml \
  --ckpt runs/full_lolv2_syn/best.pth \
  --mode unpaired \
  --low_dir ./datasets/Unpaired/DICM \
  --alpha_s 1.0 \
  --out_json eval_outputs/unpaired_dicm.json
```

> High-resolution images exceeding $1024\times1024$ (e.g., SID $2128\times1424$) are evaluated automatically with seamless feathered overlapping tiling (`tile_size=1024, overlap=64`).

### 3. Visualizing Physical Interpretability Maps

Generate side-by-side panels of Input, Spatial Collapse $p(x)$, Heteroscedastic Noise $\hat{\sigma}(x)$, SNR Gate $M_{\mathrm{snr}}(x)$, Enhanced Output, Ground Truth, and Absolute Error:

```bash
python tools/visualize_maps.py \
  --config configs/full_sice.yaml \
  --ckpt runs/full_sice/best.pth \
  --img ./datasets/SICE/SICE_Grad/108.JPG \
  --gt  ./datasets/SICE/SICE_Reshape/108.JPG \
  --out eval_outputs/sice_108_maps.png
```

### 4. Downstream ExDark Object Detection Boundary Test

```bash
# Step 1: Convert raw ExDark to stratified 20% COCO-80-aligned YOLO val split
python tools/prepare_exdark_yolo.py \
  --exdark_dir ./datasets/ExDark_raw \
  --out_dir ./datasets/ExDark

# Step 2: Evaluate zero-shot YOLOv8s on Raw vs. NA-CIDNet Enhanced ExDark
python tools/eval_exdark_yolo.py \
  --config configs/full_sice.yaml \
  --ckpt runs/full_sice/best.pth \
  --exdark_img_dir ./datasets/ExDark/images/val \
  --exdark_yaml ./datasets/ExDark/exdark.yaml \
  --out_dir eval_outputs/exdark_sice \
  --yolo_weights yolov8s.pt
```

### 5. Exporting LaTeX Booktabs Tables

```bash
python tools/export_latex_tables.py \
  --json_dir eval_outputs/ablation_jsons \
  --out_tex eval_outputs/tab_ablation.tex
```

---

## Citation

If you find NA-CIDNet useful for your research, please consider citing our work:

```bibtex
@article{nacidnet2026,
  title   = {Noise-Aware Spatially-Adaptive HVI Network for Low-Light Image Enhancement},
  author  = {First Author and Second Author and Third Author},
  journal = {Submitted to Springer Nature},
  year    = {2026}
}
```

---

## Acknowledgments

This codebase builds upon the HVI color space and dual-branch backbone of [HVI-CIDNet (CVPR 2025)](https://github.com/Fediory/HVI-CIDNet). No-reference perceptual metrics use [IQA-PyTorch (`pyiqa`)](https://github.com/chaofengc/IQA-PyTorch), and downstream detection evaluation uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics).
