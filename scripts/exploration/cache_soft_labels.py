"""Cache per-patch class fractions (soft labels) for both dates

Writes data/processed/patch_soft.npz:
    before [n_pairs, 1024, n_classes] float16  fraction of the patch's pixels per 2015 class (LBL15 ch2)
    after  [n_pairs, 1024, n_classes] float16  same for the recent class (LBL15 ch1)
Columns follow patches.CLASS_IDS (sorted class ids); row and patch order as patch_labels.npz.

Usage: uv run python scripts/exploration/cache_soft_labels.py
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from change_retrieval.data import PROCESSED, PairIndex, load_label_mask
from change_retrieval.patches import CLASS_IDS, GRID, N_CLASSES


def fractions(channel: np.ndarray, grid: int = GRID) -> np.ndarray:
    """[H, W] class-id map -> [grid*grid, N_CLASSES] class fractions per patch (row-major)"""
    h, w = channel.shape
    ph, pw = h // grid, w // grid
    p = channel.reshape(grid, ph, grid, pw).transpose(0, 2, 1, 3).reshape(grid * grid, ph * pw)
    lut = np.full(256, -1, np.int64)
    lut[CLASS_IDS] = np.arange(N_CLASSES)
    col = lut[p]
    assert (col >= 0).all(), "unknown class id in LBL15"
    out = np.zeros((grid * grid, N_CLASSES), np.float32)
    np.add.at(out, (np.repeat(np.arange(grid * grid), ph * pw), col.ravel()), 1.0)
    return out / (ph * pw)


def main():
    index = PairIndex.load()
    n = len(index.ids)
    before = np.zeros((n, GRID * GRID, N_CLASSES), np.float16)
    after = np.zeros_like(before)
    for i, pid in enumerate(tqdm(index.ids, desc="soft labels")):
        lbl = load_label_mask(pid)
        before[i], after[i] = fractions(lbl[..., 2]), fractions(lbl[..., 1])
    np.savez(PROCESSED / "patch_soft.npz", ids=np.array(index.ids), before=before, after=after)
    print(f"wrote {PROCESSED / 'patch_soft.npz'}")


if __name__ == "__main__":
    main()
