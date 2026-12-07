# Final Deliverable — Synthetic Contrast Brain MRI & Tumor Segmentation

## Contents
- `train_colab.ipynb`: Self-contained Google Colab GPU notebook reproducing data download, P3 tumor segmentation training + `dev` threshold selection, and P4 controlled `eval` comparison using P2's trained checkpoint (`p2/residual_70patients_best.pt`).
- `results/eval_summary.json`: Controlled `eval`-split metrics (populated by `p4.evaluate_split` / Colab run).
- `figures/`:
  - `metrics_comparison_eval.png` — SSIM, PSNR, and Global Dice comparison bar charts.
  - `best_examples_eval.png` — Best qualitative examples (`Baseline T1n`, `Synthetic T1c`, `Real T1c`, `Ground Truth`).
  - `failure_examples_eval.png` — Honest failure cases (missing contrast / blurred boundaries / missed tumor).

## Controlled Comparison Protocol
- **Dataset:** 100 unique BraTS-GLI 2023 patients (`p1/splits.json`: `70 train / 15 dev / 15 eval`, zero patient overlap).
- **Preprocessing:** Foreground z-score clipped to `[-3, 3]` and scaled to `[0, 1]`; enhancing tumor binary mask = `(seg == 3)`.
- **P2 Synthesis (`p2/residual_70patients_best.pt`):** Held-out `eval` (`n=15`): **SSIM 0.8793 → 0.8863**, **PSNR 23.87 → 25.42 dB**.
- **Controlled variable:** Only the input image to the **frozen** P3 Tumor U-Net changes (`Baseline T1n` vs. `Synthetic T1c` vs. `Real T1c`). Patients, preprocessing, P3 weights, and the `dev`-selected threshold stay identical.
