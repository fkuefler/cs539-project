
"""P3: predict.py; Load trained model and predict enhancing tumor masks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from p3.model import UNet2D
import json  

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_P3_DIR = _PROJECT_ROOT / "p3"

_CHECKPOINT_PATH = _P3_DIR / "checkpoints" / "best_unet.pth"
_THRESHOLD_PATH = _P3_DIR / "checkpoints" / "selected_thresholds.json"

def load_model(
    checkpoint_path=_CHECKPOINT_PATH,
    device="cpu",
):
    """Load a trained U-Net checkpoint for inference. Selected from train.py """

    checkpoint_path = Path(checkpoint_path)

    # Check whether checkpoint exists.
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {checkpoint_path}"
        )

    device = torch.device(device)

    # Load checkpoint.
    try:
        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    except Exception as e:
        raise RuntimeError(
            f"Failed to load checkpoint: {checkpoint_path}"
        ) from e

    # Validate checkpoint structure.
    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint is missing 'model_state_dict'."
        )

    # Load model configuration.
    default_config = {
        "in_channels": 1,
        "out_channels": 1,
        "features": (32, 64, 128, 256),
    }

    config = checkpoint.get("model_config", default_config)

    if not isinstance(config, dict):
        raise ValueError("Invalid model configuration.")

    # Validate configuration.
    required_config = {
        "in_channels",
        "out_channels",
        "features",
    }

    if not required_config.issubset(config):
        raise ValueError(
            "Model configuration is missing required parameters."
        )

    if not isinstance(config["features"], (list, tuple)):
        raise ValueError("'features' must be a list or tuple.")

    if not config["features"]:
        raise ValueError("'features' cannot be empty.")

    # Initialize model and load trained weights.
    try:
        model = UNet2D(**config).to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
    except Exception as e:
        raise RuntimeError(
            "Failed to initialize model or load checkpoint weights. "
            "Check architecture compatibility."
        ) from e

    # Set inference mode.
    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad = False

    return model


def load_selected_threshold(
    path=_THRESHOLD_PATH,
):
    """Returns the selected threshold from select_threshold.py """ 
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Selected threshold file not found: {path}"
        )

    try:
        with open(path, "r") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        raise ValueError(
            f"Invalid JSON in threshold file: {path}"
        ) from e

    if "threshold" not in data:
        raise KeyError(
            f"'threshold' key missing from: {path}"
        )

    threshold = data["threshold"]

    if not isinstance(threshold, (int, float)):
        raise ValueError("Threshold must be a numeric value.")

    if not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"Threshold must be between 0 and 1, got {threshold}."
        )

    return float(threshold)
 
@torch.no_grad()
def predict_probability(
    model,
    volume: np.ndarray,
    device="cpu",
    batch_size=16,
):
    """
    Predict enhancing tumor probabilities for a 3D volume.

    Args:
        model: Loaded UNet2D model.
        volume: Normalized MRI volume, shape [Z, H, W].
        device: CPU or CUDA.
        batch_size: Number of slices per inference batch.

    Returns:
        Probability volume, shape [Z, H, W], values in [0, 1].
    """

    volume = np.asarray(volume, dtype=np.float32)

    if volume.ndim != 3:
        raise ValueError(
            f"Expected volume [Z, H, W], got {volume.shape}"
        )

    if not np.isfinite(volume).all():
        raise ValueError("Input volume contains NaN or infinity.")

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    predictions = []

    for start in range(0, len(volume), batch_size):
        batch = volume[start:start + batch_size]

        # [B, H, W] -> [B, 1, H, W]
        batch_tensor = torch.from_numpy(
            np.ascontiguousarray(batch)
        ).unsqueeze(1).to(device)

        logits = model(batch_tensor)

        probabilities = torch.sigmoid(logits)

        # [B, 1, H, W] -> [B, H, W]
        predictions.append(
            probabilities.squeeze(1).cpu().numpy()
        )

    if not predictions:
        return np.empty(volume.shape, dtype=np.float32)

    return np.concatenate(predictions, axis=0).astype(np.float32)


def predict_mask(
    model,
    volume: np.ndarray,
    threshold=0.5,
    device="cpu",
    batch_size=16,
):
    """
    Predict binary enhancing tumor segmentation.

    Returns:
        Binary mask [Z, H, W], values 0 or 1.
    """

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Threshold must be between 0 and 1.")

    probabilities = predict_probability(
        model=model,
        volume=volume,
        device=device,
        batch_size=batch_size,
    )

    return (probabilities >= threshold).astype(np.uint8)


def dice_score(prediction, target, smooth=1e-6):
    """Calculate binary Dice similarity."""

    prediction = np.asarray(prediction, dtype=bool)
    target = np.asarray(target, dtype=bool)

    if prediction.shape != target.shape:
        raise ValueError("Prediction and target shapes must match.")

    intersection = np.logical_and(prediction, target).sum()

    denominator = prediction.sum() + target.sum()

    if denominator == 0:
        return 1.0

    return float(
        (2.0 * intersection + smooth) / (denominator + smooth)
    )
