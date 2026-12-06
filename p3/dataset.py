"""P3: dataset.py; MRI slice dataset using P1 preprocessing and patient splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from p1.preprocess import load_case, prepare_scans
from p1.splits import load_splits

_PROJECT_ROOT = Path(__file__).resolve().parents[1]

_RAW_DATA_DIR = _PROJECT_ROOT / "data" / "raw"
_SPLIT_PATH = _PROJECT_ROOT / "p1" / "splits.json"
_CACHE_DIR = _PROJECT_ROOT / "p3" / "cache"

class BrainTumorDataset(Dataset):
    """Loads T1c slices and binary ET masks from BraTS cases."""

    def __init__(
        self,
        raw_dir=_RAW_DATA_DIR,
        split_path=_SPLIT_PATH,
        split_name="train",
        cache_dir=_CACHE_DIR,
        norm_method="zscore",
        min_brain_fraction=0.05,
        max_cases=None,
    ):
        self.raw_dir = Path(raw_dir)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        splits = load_splits(Path(split_path))

        if split_name not in splits:
            raise ValueError(f"Unknown split: {split_name}")

        self.case_ids = splits[split_name]

        # Optional limit for quick testing.
        if max_cases is not None:
            if max_cases < 1:
                raise ValueError("max_cases must be at least 1.")

            self.case_ids = self.case_ids[:max_cases]

        self.samples = []
        self.arrays = {}

        if not self.case_ids:
            raise ValueError(f"No cases found in split '{split_name}'")

        for case_id in self.case_ids:
            t1c_path = self.cache_dir / f"{case_id}_t1c.npy"
            mask_path = self.cache_dir / f"{case_id}_et.npy"

            # Prepare each case once and cache the results.
            if not t1c_path.exists() or not mask_path.exists():
                case = load_case(
                    self.raw_dir / case_id,
                    require_targets=True,
                )

                prepared = prepare_scans(
                    case.t1n,
                    case.t1c,
                    case.seg,
                    min_brain_fraction=min_brain_fraction,
                    norm_method=norm_method,
                )

                np.save(t1c_path, prepared["t1c"])
                np.save(mask_path, prepared["et_mask"])

            t1c = np.load(t1c_path, mmap_mode="r")
            mask = np.load(mask_path, mmap_mode="r")

            if t1c.shape != mask.shape:
                raise ValueError(
                    f"Shape mismatch for {case_id}: "
                    f"T1c {t1c.shape}, mask {mask.shape}"
                )

            self.samples.extend(
                (case_id, z) for z in range(t1c.shape[0])
            )

        # Open memory-mapped arrays for indexed access.
        self.arrays = {
            case_id: (
                np.load(self.cache_dir / f"{case_id}_t1c.npy", mmap_mode="r"),
                np.load(self.cache_dir / f"{case_id}_et.npy", mmap_mode="r"),
            )
            for case_id in self.case_ids
        }

        print(
            f"Loaded {split_name}: "
            f"{len(self.case_ids)} patients, "
            f"{len(self.samples)} slices"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        case_id, z = self.samples[index]
        t1c, mask = self.arrays[case_id]

        image = np.array(t1c[z], dtype=np.float32, copy=True)
        target = np.array(mask[z], dtype=np.float32, copy=True)

        # Add channel dimension: [1, H, W].
        image = torch.from_numpy(image).unsqueeze(0)
        target = torch.from_numpy(target).unsqueeze(0)

        return image, target