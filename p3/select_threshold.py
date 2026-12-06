
"""P3: Select the best segmentation threshold using development data.

Uses P1's shared Dice metric.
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


def main():
    parser = argparse.ArgumentParser(
        description="Select the best P3 segmentation threshold using dev data."
    )

    parser.add_argument(
        "--checkpoint",
        default="p3/checkpoints/best_unet.pth",
    )
    parser.add_argument(
        "--output",
        default="p3/selected_threshold.json",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # Load development dataset.
    dataset = BrainTumorDataset(
        split_name="dev",
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    # Load trained model and checkpoint configuration.
    checkpoint = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )

    config = checkpoint.get("model_config", {})

    model = UNet2D(
        in_channels=config.get("in_channels", 1),
        out_channels=config.get("out_channels", 1),
        features=tuple(config.get("features", (32, 64, 128, 256))),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    thresholds = [
        0.10,
        0.15,
        0.20,
        0.25,
        0.30,
        0.40,
        0.50,
    ]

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

    print("\nDevelopment Threshold Results")
    print("=" * 75)

    print(
        f"{'Threshold':<15}"
        f"{'Dice':<15}"
        f"{'Predicted':<15}"
        f"{'Actual':<15}"
        f"{'Intersection':<15}"
    )

    best_threshold = None
    best_dice = -1.0

    for threshold in thresholds:

        predictions = (
            all_probabilities >= threshold
        ).numpy().astype("float32")

        targets = (
            all_masks >= 0.5
        ).numpy().astype("float32")

        dice = compute_dice(predictions, targets)

        predicted_total = int(predictions.sum())
        actual_total = int(targets.sum())

        intersection = int(
            (predictions * targets).sum()
        )

        print(
            f"{threshold:<15.2f}"
            f"{dice:<15.4f}"
            f"{predicted_total:<15}"
            f"{actual_total:<15}"
            f"{intersection:<15}"
        )

        if dice > best_dice:
            best_dice = dice
            best_threshold = threshold

    output = {
        "threshold": best_threshold,
        "development_dice": best_dice,
        "split": "dev",
        "checkpoint": args.checkpoint,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "frozen": True,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    output_path.write_text(
        json.dumps(output, indent=2) + "\n"
    )

    print("\n" + "=" * 75)
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Best development Dice: {best_dice:.4f}")
    print(f"Saved threshold to: {output_path}")


if __name__ == "__main__":
    main()
