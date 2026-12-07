"""P4: Controlled split evaluation (Baseline T1n vs Synthetic T1c vs Real T1c) + figures."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ["MPLBACKEND"] = "Agg"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from p1.metrics import compute_dice
from p1.preprocess import load_case
from p1.splits import load_splits
from p3.predict import load_model as load_tumor_model
from p3.predict import load_selected_threshold
from p4.pipeline import (
    _SYNTH_CKPT,
    _THRESHOLD_PATH,
    _TUMOR_CKPT,
    load_synthesis_model,
    run_pipeline_on_arrays,
    select_representative_slice,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _save_multi_case_grid(
    items: list[tuple[str, dict]],
    out_fig: Path,
    title: str,
) -> None:
    if not items:
        return
    n = len(items)
    fig, axes = plt.subplots(n, 4, figsize=(13, 3.2 * n), squeeze=False)
    col_titles = [
        "Baseline T1n + Pred",
        "Synthetic T1c + Pred",
        "Real T1c + Pred",
        "Real T1c + Ground Truth",
    ]

    for row, (cid, res) in enumerate(items):
        idx = select_representative_slice(res)
        z = int(res["slice_indices"][idx])
        m = res["metrics"]

        panels = [
            (res["t1n"][idx], res["baseline_mask"][idx], "autumn", f"Dice={m['dice_baseline_t1n']:.2f}"),
            (res["synth_t1c"][idx], res["synth_mask"][idx], "autumn", f"Dice={m['dice_synth_t1c']:.2f}"),
            (res["real_t1c"][idx], res["real_t1c_mask"][idx], "autumn", f"Dice={m['dice_real_t1c']:.2f}"),
            (res["real_t1c"][idx], res["true_mask"][idx], "cool", "GT"),
        ]
        for col, (img, mask, cmap, tag) in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(np.rot90(img), cmap="gray", vmin=0, vmax=1)
            m_rot = np.rot90(mask)
            ax.imshow(np.ma.masked_where(m_rot < 0.5, m_rot), cmap=cmap, alpha=0.6)
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(col_titles[col], fontsize=10, fontweight="bold")
            ax.set_xlabel(tag, fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{cid}\nz={z}", fontsize=9)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _save_metrics_bar_chart(summary: dict, out_fig: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

    axes[0].bar(
        ["Baseline T1n", "Synthetic T1c"],
        [summary["baseline_ssim_mean"], summary["synth_ssim_mean"]],
        yerr=[summary["baseline_ssim_std"], summary["synth_ssim_std"]],
        capsize=5,
        color=["#6c757d", "#2a9d8f"],
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Image Similarity (SSIM ↑)")
    axes[0].set_ylabel("SSIM vs. Real T1c")

    axes[1].bar(
        ["Baseline T1n", "Synthetic T1c"],
        [summary["baseline_psnr_mean"], summary["synth_psnr_mean"]],
        yerr=[summary["baseline_psnr_std"], summary["synth_psnr_std"]],
        capsize=5,
        color=["#6c757d", "#2a9d8f"],
    )
    axes[1].set_title("Signal Quality (PSNR ↑)")
    axes[1].set_ylabel("PSNR (dB) vs. Real T1c")

    axes[2].bar(
        ["Baseline T1n", "Synthetic T1c", "Real T1c\n(Upper Bound)"],
        [
            summary["global_dice_baseline_t1n"],
            summary["global_dice_synth_t1c"],
            summary["global_dice_real_t1c"],
        ],
        color=["#6c757d", "#2a9d8f", "#264653"],
    )
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Frozen Tumor U-Net (Global Dice ↑)")
    axes[2].set_ylabel("Enhancing Tumor Dice")

    for ax in axes:
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    fig.suptitle(
        f"Controlled Evaluation on {summary['split'].upper()} Split (n={summary['num_cases']} patients)",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_split(
    raw_dir: Path,
    splits_path: Path,
    split_name: str,
    synth_ckpt: Path,
    tumor_ckpt: Path,
    threshold_file: Path | None,
    threshold_override: float | None,
    out_json: Path,
    out_fig_dir: Path,
    max_cases: int | None = None,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    synth_model = load_synthesis_model(synth_ckpt, device=device)
    tumor_model = load_tumor_model(tumor_ckpt, device=device)
    threshold = (
        threshold_override
        if threshold_override is not None
        else load_selected_threshold(threshold_file)
    )

    splits = load_splits(splits_path)
    case_ids = splits[split_name]
    if max_cases is not None:
        case_ids = case_ids[:max_cases]

    rows: list[dict] = []
    cached_results: list[tuple[str, dict]] = []
    all_base_masks, all_synth_masks, all_real_masks, all_true_masks = [], [], [], []

    for cid in case_ids:
        case = load_case(raw_dir / cid, require_targets=True)
        res = run_pipeline_on_arrays(
            t1n_vol=case.t1n,
            synthesis_model=synth_model,
            tumor_model=tumor_model,
            device=device,
            t1c_vol=case.t1c,
            seg_vol=case.seg,
            tumor_threshold=threshold,
        )
        rows.append({"case_id": cid, **res["metrics"]})
        cached_results.append((cid, res))
        all_base_masks.append(res["baseline_mask"])
        all_synth_masks.append(res["synth_mask"])
        all_real_masks.append(res["real_t1c_mask"])
        all_true_masks.append(res["true_mask"])

    cat_true = np.concatenate(all_true_masks, axis=0)
    summary = {
        "split": split_name,
        "num_cases": len(rows),
        "frozen_threshold": threshold,
        "baseline_ssim_mean": float(np.mean([r["baseline_vs_real_t1c"]["ssim"] for r in rows])),
        "baseline_ssim_std": float(np.std([r["baseline_vs_real_t1c"]["ssim"] for r in rows])),
        "synth_ssim_mean": float(np.mean([r["synth_vs_real_t1c"]["ssim"] for r in rows])),
        "synth_ssim_std": float(np.std([r["synth_vs_real_t1c"]["ssim"] for r in rows])),
        "baseline_psnr_mean": float(np.mean([r["baseline_vs_real_t1c"]["psnr"] for r in rows])),
        "baseline_psnr_std": float(np.std([r["baseline_vs_real_t1c"]["psnr"] for r in rows])),
        "synth_psnr_mean": float(np.mean([r["synth_vs_real_t1c"]["psnr"] for r in rows])),
        "synth_psnr_std": float(np.std([r["synth_vs_real_t1c"]["psnr"] for r in rows])),
        "mean_dice_baseline_t1n": float(np.mean([r["dice_baseline_t1n"] for r in rows])),
        "mean_dice_synth_t1c": float(np.mean([r["dice_synth_t1c"] for r in rows])),
        "mean_dice_real_t1c": float(np.mean([r["dice_real_t1c"] for r in rows])),
        "global_dice_baseline_t1n": compute_dice(np.concatenate(all_base_masks, axis=0), cat_true),
        "global_dice_synth_t1c": compute_dice(np.concatenate(all_synth_masks, axis=0), cat_true),
        "global_dice_real_t1c": compute_dice(np.concatenate(all_real_masks, axis=0), cat_true),
        "per_case": rows,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n")

    ranked = sorted(cached_results, key=lambda x: x[1]["metrics"]["dice_synth_t1c"], reverse=True)
    _save_metrics_bar_chart(summary, out_fig_dir / f"metrics_comparison_{split_name}.png")
    _save_multi_case_grid(
        ranked[: min(3, len(ranked))],
        out_fig_dir / f"best_examples_{split_name}.png",
        title=f"Best Synthetic Contrast & Segmentation Examples ({split_name.upper()})",
    )
    _save_multi_case_grid(
        ranked[-min(3, len(ranked)) :][::-1],
        out_fig_dir / f"failure_examples_{split_name}.png",
        title=f"Challenging / Failure Cases ({split_name.upper()})",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run controlled P4 evaluation on dev or eval split.")
    parser.add_argument("--raw-dir", type=Path, default=_PROJECT_ROOT / "data" / "raw")
    parser.add_argument("--splits", type=Path, default=_PROJECT_ROOT / "p1" / "splits.json")
    parser.add_argument("--split-name", type=str, default="eval")
    parser.add_argument("--synth-ckpt", type=Path, default=_SYNTH_CKPT)
    parser.add_argument("--tumor-ckpt", type=Path, default=_TUMOR_CKPT)
    parser.add_argument("--threshold-file", type=Path, default=_THRESHOLD_PATH)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out-json", type=Path, default=_PROJECT_ROOT / "final" / "results" / "eval_summary.json")
    parser.add_argument("--out-fig-dir", type=Path, default=_PROJECT_ROOT / "final" / "figures")
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args()

    summary = evaluate_split(
        raw_dir=args.raw_dir,
        splits_path=args.splits,
        split_name=args.split_name,
        synth_ckpt=args.synth_ckpt,
        tumor_ckpt=args.tumor_ckpt,
        threshold_file=args.threshold_file,
        threshold_override=args.threshold,
        out_json=args.out_json,
        out_fig_dir=args.out_fig_dir,
        max_cases=args.max_cases,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "per_case"}, indent=2))


if __name__ == "__main__":
    main()
