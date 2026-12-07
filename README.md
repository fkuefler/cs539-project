# Synthetic Contrast Brain MRI and Tumor Segmentation (ECE 539 — Team G20)

End-to-end 4-stage pipeline predicting contrast-enhanced brain MRIs (`T1c`) from non-contrast scans (`T1n`) on BraTS-GLI 2023, then evaluating whether synthetic contrast improves downstream enhancing-tumor segmentation using a frozen U-Net.

## Pipeline Architecture

```text
Prepare Scans (P1) ──[T1n array]──▶ Synthesis U-Net (P2, trained) ──[Synthetic T1c]──▶ Tumor U-Net (P3, train on real T1c then freeze) ──[Tumor mask]──▶ Show Results (P4)
```

- **`p1/` (Prepare Scans & Baseline):** Downloads 100 unique BraTS-GLI 2023 patients (`t1n`, `t1c`, `seg`), verifies alignment & BraTS 2023 enhancing-tumor label (`seg == 3`), applies foreground z-score normalization (`[-3, 3] → [0, 1]`), locks zero-leakage `70/15/15` patient splits (`p1/splits.json`), and computes SSIM/PSNR/Dice metrics.
- **`p2/` (Residual Synthesis U-Net):** Residual 2D U-Net (`p2/p2_synthesis.ipynb`, trained checkpoint `p2/residual_70patients_best.pt`) trained on 70 patients with L1 loss, improving held-out `eval` image similarity from **SSIM 0.8793 → 0.8863** and **PSNR 23.87 → 25.42 dB**.
- **`p3/` (Tumor U-Net):** 4-level 2D U-Net (`GroupNorm`, `p3/train.py`) trained on real `T1c → Enhancing Tumor Mask` with weighted BCE + Soft Dice loss, threshold-tuned on `dev` (`p3/helper_evals/select_threshold.py`), then frozen for controlled comparison (`p3/predict.py`).
- **`p4/` (Integration & Evaluation):** Connects `p1`, `p2/residual_70patients_best.pt`, and frozen `p3` to compare **Baseline `T1n`** vs. **Synthetic `T1c`** vs. **Real `T1c` (upper bound)** on identical held-out patients and generate overlay figures.
- **`final/`:** One-click GPU Colab notebook (`train_colab.ipynb`), final results & figures, and reproduction guide.

## Quickstart (with `uv`)

```bash
uv sync

# 1. Download the 100 BraTS-GLI 2023 patients
uv run python -m p1.download_brats --output-dir data/raw --num-cases 100

# 2. Train P3 Tumor U-Net on real T1c + lock threshold on dev (GPU recommended — see final/train_colab.ipynb)
uv run python -m p3.train --epochs 20 --batch-size 16 --lr 1e-4
uv run python -m p3.helper_evals.select_threshold
uv run python -m p3.evaluate

# 3. Run P4 controlled comparison on held-out eval split (uses P2's p2/residual_70patients_best.pt + frozen P3)
uv run python -m p4.evaluate_split --split-name eval --out-json final/results/eval_summary.json --out-fig-dir final/figures
```
