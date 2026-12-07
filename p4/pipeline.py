"""P4: Connected pipeline — P1 Prepare Scans -> P2 Residual Synthesis -> P3 Frozen Tumor U-Net -> Show Results."""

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
import torch.nn as nn

from p1.metrics import compute_dice, evaluate_slice_stack
from p1.preprocess import load_case, prepare_scans
from p3.model import UNet2D
from p3.predict import load_model as load_tumor_model
from p3.predict import load_selected_threshold, predict_mask

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SYNTH_CKPT = _PROJECT_ROOT / "p2" / "residual_70patients_best.pt"
_TUMOR_CKPT = _PROJECT_ROOT / "p3" / "checkpoints" / "best_unet.pth"
_THRESHOLD_PATH = _PROJECT_ROOT / "p3" / "checkpoints" / "selected_threshold.json"


class ResidualSynthesis(nn.Module):
    """Exact P2 ResidualSynthesis architecture from p2/p2_synthesis.ipynb."""

    def __init__(self, features: tuple[int, ...] = (8, 16, 32)) -> None:
        super().__init__()
        self.correction = UNet2D(features=features)
        nn.init.zeros_(self.correction.output.weight)
        nn.init.zeros_(self.correction.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.correction(x)


def load_synthesis_model(
    checkpoint_path: Path | str = _SYNTH_CKPT,
    device: str | torch.device = "cpu",
) -> ResidualSynthesis:
    """Load trained P2 residual synthesis weights in frozen eval mode."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"P2 synthesis checkpoint not found: {checkpoint_path}")

    device = torch.device(device)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]

    model = ResidualSynthesis(features=(8, 16, 32)).to(device)
    model.load_state_dict(state)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def synthesize_volume(
    model: nn.Module,
    t1n_volume: np.ndarray,
    device: str | torch.device = "cpu",
    batch_size: int = 16,
) -> np.ndarray:
    """Predict synthetic T1c slices in [0, 1] from normalized T1n volume [Z, H, W]."""
    t1n_volume = np.asarray(t1n_volume, dtype=np.float32)
    if t1n_volume.ndim != 3:
        raise ValueError(f"Expected [Z, H, W], got {t1n_volume.shape}")

    device = torch.device(device)
    model = model.to(device)
    model.eval()

    preds = []
    for start in range(0, len(t1n_volume), batch_size):
        batch = torch.from_numpy(np.ascontiguousarray(t1n_volume[start : start + batch_size]))
        batch = batch.unsqueeze(1).to(device)
        out = torch.clamp(model(batch), 0.0, 1.0)
        preds.append(out.squeeze(1).cpu().numpy())

    if not preds:
        return np.empty(t1n_volume.shape, dtype=np.float32)
    return np.concatenate(preds, axis=0).astype(np.float32)


def run_pipeline_on_arrays(
    t1n_vol: np.ndarray,
    synthesis_model: nn.Module,
    tumor_model: nn.Module,
    device: str | torch.device = "cpu",
    t1c_vol: np.ndarray | None = None,
    seg_vol: np.ndarray | None = None,
    tumor_threshold: float = 0.5,
    norm_method: str = "zscore",
) -> dict:
    """Run all 4 pipeline stages on a single patient volume using P2 and frozen P3."""
    # Stage 1: Prepare Scans (P1)
    prep = prepare_scans(t1n_vol, t1c_vol, seg_vol, norm_method=norm_method)
    t1n_slices = prep["t1n"]

    # Stage 2: Synthesis U-Net (P2 residual model)
    synth_t1c = synthesize_volume(synthesis_model, t1n_slices, device=device)

    # Stage 3: Tumor U-Net (P3 frozen model, same weights & threshold)
    base_mask = predict_mask(
        tumor_model, t1n_slices, threshold=tumor_threshold, device=device
    ).astype(np.float32)
    synth_mask = predict_mask(
        tumor_model, synth_t1c, threshold=tumor_threshold, device=device
    ).astype(np.float32)

    result: dict = {
        "slice_indices": prep["slice_indices"],
        "t1n": t1n_slices,
        "synth_t1c": synth_t1c,
        "baseline_mask": base_mask,
        "synth_mask": synth_mask,
        "metrics": {},
    }

    if "t1c" in prep:
        real_t1c = prep["t1c"]
        result["real_t1c"] = real_t1c
        result["metrics"]["baseline_vs_real_t1c"] = evaluate_slice_stack(t1n_slices, real_t1c)
        result["metrics"]["synth_vs_real_t1c"] = evaluate_slice_stack(synth_t1c, real_t1c)

        if "et_mask" in prep:
            true_mask = prep["et_mask"]
            real_mask = predict_mask(
                tumor_model, real_t1c, threshold=tumor_threshold, device=device
            ).astype(np.float32)
            result["true_mask"] = true_mask
            result["real_t1c_mask"] = real_mask
            result["metrics"]["dice_baseline_t1n"] = compute_dice(base_mask, true_mask)
            result["metrics"]["dice_synth_t1c"] = compute_dice(synth_mask, true_mask)
            result["metrics"]["dice_real_t1c"] = compute_dice(real_mask, true_mask)

    return result


def select_representative_slice(result: dict) -> int:
    """Pick the axial slice with the largest ground-truth tumor area (or middle slice)."""
    if "true_mask" in result and float(result["true_mask"].sum()) > 0:
        return int(np.argmax(result["true_mask"].sum(axis=(1, 2))))
    return len(result["slice_indices"]) // 2


def save_pipeline_figure(result: dict, out_fig: Path, case_id: str = "case") -> None:
    """Stage 4: Show Results (P4) — save image + tumor overlay comparison figure."""
    if len(result["slice_indices"]) == 0:
        return

    idx = select_representative_slice(result)
    z = int(result["slice_indices"][idx])
    has_targets = "real_t1c" in result and "true_mask" in result
    ncols = 5 if has_targets else 2
    fig, axes = plt.subplots(1, ncols, figsize=(3.2 * ncols, 3.6))

    axes[0].imshow(np.rot90(result["t1n"][idx]), cmap="gray", vmin=0, vmax=1)
    m_base = np.rot90(result["baseline_mask"][idx])
    axes[0].imshow(np.ma.masked_where(m_base < 0.5, m_base), cmap="autumn", alpha=0.6)
    d_base = result["metrics"].get("dice_baseline_t1n")
    axes[0].set_title(
        f"Baseline T1n (z={z})" + (f"\nDice={d_base:.3f}" if d_base is not None else "")
    )

    axes[1].imshow(np.rot90(result["synth_t1c"][idx]), cmap="gray", vmin=0, vmax=1)
    m_synth = np.rot90(result["synth_mask"][idx])
    axes[1].imshow(np.ma.masked_where(m_synth < 0.5, m_synth), cmap="autumn", alpha=0.6)
    d_synth = result["metrics"].get("dice_synth_t1c")
    axes[1].set_title(
        "Synth T1c + Pred" + (f"\nDice={d_synth:.3f}" if d_synth is not None else "")
    )

    if has_targets:
        axes[2].imshow(np.rot90(result["real_t1c"][idx]), cmap="gray", vmin=0, vmax=1)
        m_real = np.rot90(result["real_t1c_mask"][idx])
        axes[2].imshow(np.ma.masked_where(m_real < 0.5, m_real), cmap="autumn", alpha=0.6)
        d_real = result["metrics"].get("dice_real_t1c")
        axes[2].set_title(
            "Real T1c + Pred" + (f"\nDice={d_real:.3f}" if d_real is not None else "")
        )

        axes[3].imshow(np.rot90(result["real_t1c"][idx]), cmap="gray", vmin=0, vmax=1)
        m_true = np.rot90(result["true_mask"][idx])
        axes[3].imshow(np.ma.masked_where(m_true < 0.5, m_true), cmap="cool", alpha=0.6)
        axes[3].set_title("Real T1c + Ground Truth")

        diff = np.abs(result["synth_t1c"][idx] - result["real_t1c"][idx])
        axes[4].imshow(np.rot90(diff), cmap="magma", vmin=0, vmax=0.5)
        axes[4].set_title("|Synth - Real T1c|")

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(case_id, fontsize=11)
    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run integrated P4 pipeline on a BraTS case.")
    parser.add_argument("--case-dir", type=Path, required=True)
    parser.add_argument("--synth-ckpt", type=Path, default=_SYNTH_CKPT)
    parser.add_argument("--tumor-ckpt", type=Path, default=_TUMOR_CKPT)
    parser.add_argument("--threshold-file", type=Path, default=_THRESHOLD_PATH)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--out-fig", type=Path, default=Path("final/figures/single_case.png"))
    parser.add_argument("--no-targets", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    synth_model = load_synthesis_model(args.synth_ckpt, device=device)
    tumor_model = load_tumor_model(args.tumor_ckpt, device=device)
    threshold = (
        args.threshold
        if args.threshold is not None
        else load_selected_threshold(args.threshold_file)
    )

    case = load_case(args.case_dir, require_targets=not args.no_targets)
    res = run_pipeline_on_arrays(
        t1n_vol=case.t1n,
        synthesis_model=synth_model,
        tumor_model=tumor_model,
        device=device,
        t1c_vol=case.t1c,
        seg_vol=case.seg,
        tumor_threshold=threshold,
    )
    save_pipeline_figure(res, args.out_fig, case_id=case.case_id)
    print(json.dumps({"case_id": case.case_id, "threshold": threshold, "metrics": res["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
