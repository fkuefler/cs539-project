
"""P3: evaluate.py; Final segmentation evaluation using the frozen development threshold."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from p1.metrics import compute_dice
from p3.dataset import BrainTumorDataset
from p3.model import UNet2D

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_P3_DIR = _PROJECT_ROOT / "p3"

_CHECKPOINT_PATH = _P3_DIR / "checkpoints" / "best_unet.pth"
_THRESHOLD_PATH = _P3_DIR / "checkpoints" / "selected_threshold.json"
_RESULTS_PATH = _P3_DIR / "results" / "eval_results.json"

def evaluate_model(
    checkpoint_path=_CHECKPOINT_PATH,
    threshold_path=_THRESHOLD_PATH,
    output_path=_RESULTS_PATH,
    batch_size= 16,
):
    """Run final segmentation evaluation using the frozen development threshold."""

    threshold_path = Path(threshold_path)
    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)
    
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # Load frozen threshold selected using development data.
    

    if not threshold_path.exists():
        raise FileNotFoundError(
            f"Threshold file not found: {threshold_path}"
        )

    threshold_config = json.loads(
        threshold_path.read_text()
    )

    if threshold_config.get("split") != "dev":
        raise ValueError(
            "Threshold must have been selected using development data."
        )

    threshold = float(threshold_config["threshold"])

    print(f"Frozen threshold: {threshold:.2f}")

    # Load final evaluation dataset.
    dataset = BrainTumorDataset(
        split_name="eval",
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    # Load trained model.
    model = UNet2D().to(device)
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint file not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for images, masks in loader:

            images = images.to(device)

            probabilities = torch.sigmoid(
                model(images)
            )

            predictions = (
                probabilities >= threshold
            )

            all_predictions.append(
                predictions.cpu().numpy().astype(np.float32)
            )

            all_targets.append(
                (masks >= 0.5).cpu().numpy().astype(np.float32)
            )

    predictions = np.concatenate(
        all_predictions,
        axis=0,
    )

    targets = np.concatenate(
        all_targets,
        axis=0,
    )

    # Global Dice across the entire evaluation split.
    dice = compute_dice(
        predictions,
        targets,
    )

    intersection = int(
        np.sum(predictions * targets)
    )

    predicted_pixels = int(predictions.sum())
    actual_pixels = int(targets.sum())

    # Calculate precision and recall.
    precision = (
        intersection / predicted_pixels
        if predicted_pixels > 0
        else 0.0
    )

    recall = (
        intersection / actual_pixels
        if actual_pixels > 0
        else 0.0
    )

    results = {
        "split": "eval",
        "num_cases": len(dataset.case_ids),
        "num_slices": len(dataset),
        "threshold": threshold,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "predicted_tumor_pixels": predicted_pixels,
        "actual_tumor_pixels": actual_pixels,
        "intersection": intersection,
        "checkpoint": str(checkpoint_path),
        "threshold_file": str(threshold_path),
    }

    # Save final evaluation results.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(results, indent=2) + "\n"
    )

    print("\nFinal Evaluation Results")
    print("=" * 55)
    print(f"Cases:               {len(dataset.case_ids)}")
    print(f"Slices:              {len(dataset)}")
    print(f"Frozen threshold:    {threshold:.2f}")
    print(f"Dice:                {dice:.4f}")
    print(f"Precision:           {precision:.4f}")
    print(f"Recall:              {recall:.4f}")
    print(f"Predicted pixels:    {predicted_pixels}")
    print(f"Actual pixels:       {actual_pixels}")
    print("=" * 55)

    print(f"\nResults saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate P3 on the held-out evaluation split."
    )

    parser.add_argument(
        "--checkpoint",
        default=_CHECKPOINT_PATH,
    )

    parser.add_argument(
        "--threshold-file",
        default=_THRESHOLD_PATH,
    )

    parser.add_argument(
        "--output",
        default=_RESULTS_PATH,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    evaluate_model(
        checkpoint_path=args.checkpoint,
        threshold_path=args.threshold_file,
        output_path=args.output,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
