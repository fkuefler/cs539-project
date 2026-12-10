# P3 - Tumor classification model 

Owner: Daniel Hwang

Model files:
- `dataset.py`: Defines the BrainTumorDataset PyTorch dataset class for loading BraTS MRI slices and enhancing tumor (ET) segmentation masks.
- `model.py`: Defines the 2D U-Net architecture used for binary enhancing tumor segmentation.
- `train.py`: Trains the 2D U-Net model for enhancing tumor (ET) segmentation using T1c MRI slices and their corresponding binary masks.
- `select_threshold.py`: Selects the best segmentation threshold and saves the selected threshold and development Dice score to a JSON file for final evaluation.
- `predict.py`: Defines functions for loading the trained U-Net model and generating enhancing tumor segmentation predictions from 3D MRI volumes.
- `evaluate.py`: Performs final evaluation on FE split using the trained U-Net checkpoint and the frozen probability threshold.

Development aids
- `inspect_dataset.py`: Inspects the dataset distribution, reporting tumor-containing slices, empty slices, total tumor pixels, and tumor slice area statistics.
- `evaluate_thresholds.py`: Evaluates pixel Dice scores across multiple probability thresholds to compare segmentation performance. 

#### data download example (P1 - to be done before training or loading):
```
python -m p1.download_brats --output-dir data/raw --num-cases 100
```

## Model training:
#### model training
```
python -m p3.train --epochs 30 --batch-size 16
```

#### select threshold
```
python -m p3.helper_evals.select_threshold
```

#### evaluation
```
python -m p3.evaluate
```
## Note: loading model
```
see predict.py
```

## Other evaluation script runs.
```
python -m p3.helper_evals.inspect_dataset
python -m p3.helper_evals.evaluate_thresholds
```

## Google Colab run:
download P3_Full_Test.ipynb
Add the file to colab and begin running.

if you have a pretrained .pth file, add it to a checkpoints folder under p3 after downloading from git and forgo the training cell.
