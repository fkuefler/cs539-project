# Final Deliverable — Synthetic Contrast Brain MRI & Tumor Segmentation

## Controlled Final Results (`eval` Split, `n = 15` Held-Out Patients)

All three inputs were evaluated using the exact same patients, foreground z-score preprocessing (`[-3, 3] → [0, 1]`), frozen P3 Tumor U-Net weights (`p3/checkpoints/best_unet.pth`), and `dev`-selected threshold (`0.91`):

| Input to Frozen P3 Model | SSIM vs. Real `T1c` ↑ | PSNR (dB) ↑ | Global Tumor Dice ↑ | Mean Patient Dice ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline (`T1n`)** | `0.879 ± 0.031` | `23.87 ± 2.20` | `0.148` | `0.074` |
| **Synthetic `T1c` (P2)** | **`0.886 ± 0.027`** | **`25.42 ± 1.32`** | `0.120` | `0.046` |
| **Real `T1c` (Upper Bound)** | `1.000` | `∞` | **`0.852`** | **`0.851`** |

### Key Finding
- **P3 Tumor U-Net (Upper Bound)** reaches **0.852 Global Dice** (`Precision 0.836`, `Recall 0.868`) on real `T1c`, confirming the downstream evaluator is strong.
- **P2 Residual Synthesis** improves whole-image similarity (**+0.007 SSIM**, **+1.56 dB PSNR**) and cuts cross-patient PSNR variance nearly in half (`±2.20 → ±1.32 dB`).
- **Downstream Tumor Dice does not improve** (`0.148 → 0.120`): because L1 loss optimizes average error across 99% normal brain tissue and `T1n` alone lacks physiological contrast cues, the synthesis model smooths tissue intensities rather than generating bright enhancing tumor rims. This demonstrates why task-based evaluation (Dice) is essential alongside whole-image metrics (SSIM/PSNR).

## Contents
- [train_colab.ipynb](train_colab.ipynb): Self-contained Colab GPU notebook reproducing data download, P3 training + `dev` threshold selection, and P4 controlled `eval` comparison using `p2/residual_70patients_best.pt`.
- [results/eval_summary.json](results/eval_summary.json): Full per-patient and aggregate metrics across all 15 held-out `eval` patients.
- [figures/metrics_comparison_eval.png](figures/metrics_comparison_eval.png): SSIM, PSNR, and Global Dice comparison bar charts.
- [figures/best_examples_eval.png](figures/best_examples_eval.png): Top qualitative examples (`Baseline T1n`, `Synthetic T1c`, `Real T1c`, `Ground Truth`).
- [figures/failure_examples_eval.png](figures/failure_examples_eval.png): Failure analysis showing missed enhancing tumor rims and smoothing.
