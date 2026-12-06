
"""P3: train.py; Train enhancing tumor segmentation U-Net with weighted BCE + Dice."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from p3.dataset import BrainTumorDataset
from p3.model import UNet2D

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_P3_DIR = _PROJECT_ROOT / "p3"

_RAW_DATA_DIR = _PROJECT_ROOT / "data" / "raw"
_SPLIT_PATH = _PROJECT_ROOT / "p1" / "splits.json"
_CACHE_DIR = _P3_DIR / "cache"
_CHECKPOINT_PATH = _P3_DIR / "checkpoints" / "best_unet.pth"

def dice_loss(logits, targets, smooth=1.0):
    """Soft Dice loss for binary segmentation."""

    probabilities = torch.sigmoid(logits)

    intersection = (probabilities * targets).sum(dim=(1, 2, 3))
    denominator = (
        probabilities.sum(dim=(1, 2, 3))
        + targets.sum(dim=(1, 2, 3))
    )

    dice = (2.0 * intersection + smooth) / (denominator + smooth)

    return 1.0 - dice.mean()


def combined_loss(logits, targets, pos_weight=20.0):
    """Weighted BCE + Dice loss."""

    weight = torch.tensor(
        [pos_weight],
        dtype=logits.dtype,
        device=logits.device,
    )

    bce = nn.functional.binary_cross_entropy_with_logits(
        logits,
        targets,
        pos_weight=weight,
    )

    dice = dice_loss(logits, targets)

    return bce + dice


@torch.no_grad()
def evaluate_model(
    model,
    loader,
    device,
    threshold=0.2,
    pos_weight=20.0,
):
    """Evaluate segmentation using weighted loss and global Dice."""

    model.eval()

    intersection = 0
    predicted_total = 0
    target_total = 0
    total_loss = 0.0
    num_batches = 0

    for images, masks in loader:
        images = images.to(device)
        masks = masks.to(device)

        logits = model(images)

        loss = combined_loss(
            logits,
            masks,
            pos_weight=pos_weight,
        )

        predictions = torch.sigmoid(logits) >= threshold
        targets = masks >= 0.5

        intersection += (predictions & targets).sum().item()
        predicted_total += predictions.sum().item()
        target_total += targets.sum().item()

        total_loss += loss.item()
        num_batches += 1

    denominator = predicted_total + target_total

    dice = (
        2.0 * intersection / denominator
        if denominator > 0
        else 1.0
    )

    return {
        "loss": total_loss / max(num_batches, 1),
        "dice": dice,
    }


def calculate_pos_weight(dataset, max_pos_weight=20.0):
    """Calculate foreground/background ratio from training masks."""

    positive_pixels = 0
    total_pixels = 0

    for i in range(len(dataset)):
        _, mask = dataset[i]

        positive_pixels += mask.sum().item()
        total_pixels += mask.numel()

    negative_pixels = total_pixels - positive_pixels

    if positive_pixels == 0:
        raise ValueError("Training dataset contains no tumor pixels.")

    raw_weight = negative_pixels / positive_pixels
    applied_weight = min(raw_weight, max_pos_weight)

    print(f"Raw positive class weight: {raw_weight:.2f}")
    print(f"Applied positive class weight: {applied_weight:.2f}")

    return float(applied_weight)


def train_model(
    raw_dir=_RAW_DATA_DIR,
    split_path=_SPLIT_PATH,
    cache_dir=_CACHE_DIR,
    checkpoint_path=_CHECKPOINT_PATH,
    epochs=30,
    batch_size=4,
    learning_rate=1e-4,
    num_workers=0,
    max_pos_weight=20.0,
    eval_threshold=0.2,
    device=None,
):
    """Train U-Net on real T1c images and enhancing tumor masks."""

    raw_dir = Path(raw_dir)
    split_path = Path(split_path)
    cache_dir = Path(cache_dir)
    checkpoint_path = Path(checkpoint_path)

    device = device or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    device = torch.device(device)

    train_dataset = BrainTumorDataset(
        raw_dir=raw_dir,
        split_path=split_path,
        split_name="train",
        cache_dir=cache_dir,
    )

    dev_dataset = BrainTumorDataset(
        raw_dir=raw_dir,
        split_path=split_path,
        split_name="dev",
        cache_dir=cache_dir,
    )

    if len(train_dataset) == 0 or len(dev_dataset) == 0:
        raise ValueError("Training and development datasets must not be empty.")

    pos_weight = calculate_pos_weight(
        train_dataset,
        max_pos_weight=max_pos_weight,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    dev_loader = DataLoader(
        dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model = UNet2D().to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    best_dice = -1.0
    history = []

    print(f"\nTraining on: {device}")
    print(f"Training slices: {len(train_dataset)}")
    print(f"Development slices: {len(dev_dataset)}")
    print(f"Evaluation threshold: {eval_threshold}")

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for images, masks in train_loader:
            images = images.to(device)
            masks = masks.to(device)

            optimizer.zero_grad()

            logits = model(images)

            loss = combined_loss(
                logits,
                masks,
                pos_weight=pos_weight,
            )

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)

        dev_metrics = evaluate_model(
            model,
            dev_loader,
            device,
            threshold=eval_threshold,
            pos_weight=pos_weight,
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Dev Loss: {dev_metrics['loss']:.4f} "
            f"Dev Dice: {dev_metrics['dice']:.4f}"
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "dev_loss": dev_metrics["loss"],
            "dev_dice": dev_metrics["dice"],
        })

        if dev_metrics["dice"] > best_dice:
            best_dice = dev_metrics["dice"]

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": {
                        "in_channels": 1,
                        "out_channels": 1,
                        "features": (32, 64, 128, 256),
                    },
                    "epoch": epoch + 1,
                    "dev_dice": best_dice,
                    "pos_weight": pos_weight,
                    "eval_threshold": eval_threshold,
                },
                checkpoint_path,
            )

            print(f"  Saved best checkpoint: {checkpoint_path}")

    print(f"\nBest development Dice: {best_dice:.4f}")

    return {
        "best_dev_dice": best_dice,
        "history": history,
        "checkpoint": str(checkpoint_path),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train P3 tumor segmentation model."
    )

    parser.add_argument("--raw-dir", default=_RAW_DATA_DIR)
    parser.add_argument("--splits", default=_SPLIT_PATH)
    parser.add_argument("--cache-dir", default=_CACHE_DIR)
    parser.add_argument(
        "--checkpoint",
        default=_CHECKPOINT_PATH,
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-pos-weight", type=float, default=20.0)
    parser.add_argument("--threshold", type=float, default=0.2)

    args = parser.parse_args()

    train_model(
        raw_dir=args.raw_dir,
        split_path=args.splits,
        cache_dir=args.cache_dir,
        checkpoint_path=args.checkpoint,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        num_workers=args.workers,
        max_pos_weight=args.max_pos_weight,
        eval_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
