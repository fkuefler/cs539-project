"""P3: select_threshold.py; Select the best segmentation threshold using development data.

Uses P1's shared Dice metric.
Performs coarse and fine threshold searches.
Saves the selected threshold for final evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from p1.metrics import compute_dice
from p3.dataset import BrainTumorDataset
from p3.model import UNet2D

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

_P3_DIR = _PROJECT_ROOT / "p3"

_CHECKPOINT_PATH = _P3_DIR / "checkpoints" / "best_unet.pth"
_THRESHOLD_OUTPUT_PATH = (
    _P3_DIR / "checkpoints" / "selected_threshold.json"
)

_DEFAULT_THRESHOLDS = [
    0.05, 0.10, 0.15, 0.20, 0.25,
    0.30, 0.35, 0.40, 0.45, 0.50,
    0.55, 0.60, 0.65, 0.70, 0.75,
    0.80, 0.85, 0.90, 0.95,
]


def evaluate_thresholds(
    probabilities: torch.Tensor,
    masks: torch.Tensor,
    thresholds: list[float],
) -> dict:
    """Evaluate Dice and pixel counts across probability thresholds."""

    results = {}

    targets = (masks >= 0.5).numpy().astype("float32")

    for threshold in thresholds:
        predictions = (
            probabilities >= threshold
        ).numpy().astype("float32")

        dice = compute_dice(predictions, targets)

        predicted_total = int(predictions.sum())
        actual_total = int(targets.sum())

        intersection = int(
            (predictions * targets).sum()
        )

        results[threshold] = {
            "dice": dice,
            "predicted_pixels": predicted_total,
            "actual_pixels": actual_total,
            "intersection": intersection,
        }

    return results


def fine_tune_threshold(
    probabilities: torch.Tensor,
    masks: torch.Tensor,
    selected_threshold: float,
) -> dict:
    """Fine-tune the selected threshold within +/- 0.03."""

    thresholds = [
        round(selected_threshold + offset * 0.01, 2)
        for offset in range(-3, 4)
    ]

    return evaluate_thresholds(
        probabilities=probabilities,
        masks=masks,
        thresholds=thresholds,
    )


def print_results(results: dict) -> None:
    """Print threshold evaluation results."""

    print(
        f"{'Threshold':<15}"
        f"{'Dice':<15}"
        f"{'Predicted':<15}"
        f"{'Actual':<15}"
        f"{'Intersection':<15}"
    )

    for threshold, values in results.items():
        print(
            f"{threshold:<15.2f}"
            f"{values['dice']:<15.4f}"
            f"{values['predicted_pixels']:<15}"
            f"{values['actual_pixels']:<15}"
            f"{values['intersection']:<15}"
        )


def select_threshold(
    checkpoint_path=_CHECKPOINT_PATH,
    output_path=_THRESHOLD_OUTPUT_PATH,
    batch_size=16,
):
    """Select the best segmentation threshold using development data."""

    checkpoint_path = Path(checkpoint_path)
    output_path = Path(output_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # Load development dataset.
    dataset = BrainTumorDataset(
        split_name="dev",
    )

    if len(dataset) == 0:
        raise ValueError("No slices found in development split.")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    # Load trained model and checkpoint configuration.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint.get("model_config", {})

    model = UNet2D(
        in_channels=config.get("in_channels", 1),
        out_channels=config.get("out_channels", 1),
        features=tuple(
            config.get("features", (32, 64, 128, 256))
        ),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Generate probabilities only once.
    all_probabilities = []
    all_masks = []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device)

            probabilities = torch.sigmoid(model(images))

            all_probabilities.append(probabilities.cpu())
            all_masks.append(masks.cpu())

    all_probabilities = torch.cat(all_probabilities, dim=0)
    all_masks = torch.cat(all_masks, dim=0)

    # STEP 1: Coarse threshold search.
    print("\nSTEP 1: Coarse Threshold Search")
    print("=" * 75)

    coarse_results = evaluate_thresholds(
        probabilities=all_probabilities,
        masks=all_masks,
        thresholds=_DEFAULT_THRESHOLDS,
    )

    print_results(coarse_results)

    best_coarse_threshold = max(
        coarse_results,
        key=lambda threshold: coarse_results[threshold]["dice"],
    )

    print("-" * 75)
    print(f"Best coarse threshold: {best_coarse_threshold:.2f}")
    print(
        f"Best coarse Dice: "
        f"{coarse_results[best_coarse_threshold]['dice']:.4f}"
    )

    # STEP 2: Fine threshold search.
    print("\nSTEP 2: Fine Threshold Search")

    fine_thresholds = [
        round(best_coarse_threshold + offset * 0.01, 2)
        for offset in range(-3, 4)
    ]

    print(
        f"Searching from {fine_thresholds[0]:.2f} "
        f"to {fine_thresholds[-1]:.2f} "
        f"in increments of 0.01"
    )

    fine_results = fine_tune_threshold(
        probabilities=all_probabilities,
        masks=all_masks,
        selected_threshold=best_coarse_threshold,
    )

    print("=" * 75)
    print_results(fine_results)

    # STEP 3: Select final threshold.
    best_threshold = max(
        fine_results,
        key=lambda threshold: fine_results[threshold]["dice"],
    )

    best_dice = fine_results[best_threshold]["dice"]

    output = {
        "threshold": best_threshold,
        "development_dice": best_dice,
        "coarse_threshold": best_coarse_threshold,
        "coarse_dice": coarse_results[best_coarse_threshold]["dice"],
        "split": "dev",
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "frozen": True,
    }

    # Save selected threshold.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(output, indent=2) + "\n"
    )

    print("\n" + "=" * 75)
    print("FINAL OPTIMAL THRESHOLD")
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Best development Dice: {best_dice:.4f}")
    print(f"Saved threshold to: {output_path}")

    return output


def main():
    parser = argparse.ArgumentParser(
        description="Select the best P3 segmentation threshold using dev data."
    )

    parser.add_argument(
        "--checkpoint",
        default=str(_CHECKPOINT_PATH),
    )
    parser.add_argument(
        "--output",
        default=str(_THRESHOLD_OUTPUT_PATH),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    select_threshold(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()