"""P3: evaluate_thresholds.py; Evaluate segmentation Dice across probability thresholds."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from p3.dataset import BrainTumorDataset
from p3.model import UNet2D

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

_P3_DIR = _PROJECT_ROOT / "p3"

_CHECKPOINT_PATH = _P3_DIR / "checkpoints" / "best_unet.pth"
_SPLIT_PATH = _PROJECT_ROOT / "p1" / "splits.json"
_RAW_DATA_DIR = _PROJECT_ROOT / "data" / "raw"


def evaluate_thresholds(
    checkpoint_path: _CHECKPOINT_PATH,
    split_name: str = "dev",
    split_path: Path = _SPLIT_PATH,
    raw_dir: Path = _RAW_DATA_DIR,
    max_cases: int | None = None,
    thresholds: list[float] | None = None,
    device: str | None = None,
) -> dict:
    """Evaluate pixel-level Dice across multiple probability thresholds."""

    checkpoint_path = Path(checkpoint_path)
    split_path = Path(split_path)
    raw_dir = Path(raw_dir)

    if thresholds is None:
        thresholds = [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    device = torch.device(device)

    # Load dataset.
    dataset = BrainTumorDataset(
        raw_dir=raw_dir,
        split_path=split_path,
        split_name=split_name,
        max_cases=max_cases,
    )

    if len(dataset) == 0:
        raise ValueError(f"No slices found in split '{split_name}'.")

    # Load trained model.
    model = UNet2D().to(device)

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Store intersection, predicted pixels, and actual pixels.
    totals = {
        threshold: {
            "intersection": 0,
            "predicted": 0,
            "actual": 0,
        }
        for threshold in thresholds
    }

    total_actual = 0

    with torch.no_grad():
        for i in range(len(dataset)):
            image, target = dataset[i]

            image = image.unsqueeze(0).to(device)
            target = target.unsqueeze(0).to(device)

            probabilities = torch.sigmoid(model(image))

            total_actual += int(target.sum().item())

            for threshold in thresholds:
                prediction = (probabilities > threshold).float()

                totals[threshold]["intersection"] += int(
                    (prediction * target).sum().item()
                )
                totals[threshold]["predicted"] += int(
                    prediction.sum().item()
                )
                totals[threshold]["actual"] += int(
                    target.sum().item()
                )

    # Calculate global pixel-level Dice for each threshold.
    results = {}

    print("\nSegmentation Threshold Evaluation")
    print("=" * 75)
    print(f"Split: {split_name}")
    print(f"Device: {device}")
    print(f"Cases: {len(dataset.case_ids)}")
    print(f"Slices: {len(dataset)}")
    print(f"Total actual tumor pixels: {total_actual}")
    print("-" * 75)

    print(
        f"{'Threshold':<12}"
        f"{'Dice':<12}"
        f"{'Predicted':<15}"
        f"{'Actual':<12}"
        f"{'Intersection':<15}"
    )

    for threshold, values in totals.items():
        intersection = values["intersection"]
        predicted = values["predicted"]
        actual = values["actual"]

        denominator = predicted + actual

        # Return 1 only when both prediction and target are empty.
        dice = (
            2.0 * intersection / denominator
            if denominator > 0
            else 1.0
        )

        results[threshold] = {
            "dice": dice,
            "predicted_pixels": predicted,
            "actual_pixels": actual,
            "intersection": intersection,
        }

        print(
            f"{threshold:<12.2f}"
            f"{dice:<12.4f}"
            f"{predicted:<15}"
            f"{actual:<12}"
            f"{intersection:<15}"
        )

    best_threshold = max(
        results,
        key=lambda threshold: results[threshold]["dice"],
    )

    print("-" * 75)
    print(f"Best threshold: {best_threshold:.2f}")
    print(f"Best Dice: {results[best_threshold]['dice']:.4f}")

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate P3 segmentation at different thresholds."
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("p3/checkpoints/best_unet.pth"),
    )
    parser.add_argument("--split", default="dev")
    parser.add_argument("--split-path", type=Path, default=Path("p1/splits.json"))
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5],
    )
    parser.add_argument("--device", default=None)

    args = parser.parse_args()

    evaluate_thresholds(
        checkpoint_path=args.checkpoint,
        split_name=args.split,
        split_path=args.split_path,
        raw_dir=args.raw_dir,
        max_cases=args.max_cases,
        thresholds=args.thresholds,
        device=args.device,
    )


if __name__ == "__main__":
    main()