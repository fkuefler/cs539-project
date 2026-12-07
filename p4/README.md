# P4 — Integrated Pipeline & Controlled Evaluation

- `pipeline.py`: Connects `p1.preprocess` (`Prepare Scans`) → `p2/residual_70patients_best.pt` (`ResidualSynthesis` from `p2/p2_synthesis.ipynb`) → `p3.predict` (`Frozen Tumor U-Net`) → overlay visualization & metrics.
- `evaluate_split.py`: Runs the controlled comparison (`Baseline T1n` vs. `Synthetic T1c` vs. `Real T1c` upper bound) across `dev` or `eval` using identical patients, preprocessing, frozen P3 weights, and locked `dev` threshold, generating summary JSON and presentation figures.
