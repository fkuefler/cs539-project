# P2 — Predicting a contrast-enhanced MRI

My part of the project was to see how closely we could predict a patient’s contrast-enhanced MRI (T1c) using their scan without contrast (T1n). Since we had both scans for each patient, I could compare the model’s prediction with the real image.

I first tried training a U-Net to predict the whole image. In an early test, the prediction looked washed out and lost detail that was already visible in the original scan. I switched to a residual U-Net so the model could start with the original image and learn how much to brighten or darken each pixel.

I used the team’s patient splits to train on 70 patients and choose a checkpoint using 15 development patients. The third epoch had the lowest development error. I used those weights to evaluate the model on the final 15 patients.

## Results

| Average across 15 held-out patients | Original T1n | Synthetic T1c |
|---|---:|---:|
| SSIM (higher is better) | 0.8793 | 0.8863 |
| PSNR in dB (higher is better) | 23.8683 | 25.4242 |
| Error inside the enhancing tumor (lower is better) | 0.2767 | 0.2825 |

Both whole-image scores improved. The harder part was predicting where the contrast would show up around the tumor. In the real scan below, there’s a bright rim around the dark area in the lower right. The model picked up the dark area but missed most of that rim. Across all 15 patients, the prediction reduced brightness error inside the tumor for only 6.

![Original scan, model prediction, and real contrast scan](final_heldout_example.png)

## Using my results

`p2_synthesis.ipynb` contains the code I used to prepare the scans, train the model, and evaluate it. `residual_70patients_best.pt` contains the weights from the third epoch, and `residual_70patients_eval_results.csv` has the results for each patient.

For the segmentation step, I saved one prediction in `BraTS-GLI-00005-000_synthetic.npz`. Load `synthetic_t1c` for the predicted slices and use `slice_indices` to match each slice to its original position.
