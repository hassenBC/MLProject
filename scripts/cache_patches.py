"""Cache patch-level embeddings and labels for the patch classifiers.

Writes (row order = pairs.json, patch order = row-major over the 32x32 grid):
    data/processed/patch_emb.npy      float16 memmap [n_pairs, 2, 1024 patches, 1024 dims]
                                      date 0 = 2015 (IMG15), date 1 = recent (IMG)
    data/processed/patch_labels.npz   before [n, 1024] uint8   majority 2015 class (LBL15 ch2)
                                      after  [n, 1024] uint8   majority recent class (LBL15 ch1)
                                      change [n, 1024] float16 fraction of changed pixels (ch0)

Usage: uv run python scripts/cache_patches.py
"""

from __future__ import annotations

import numpy as np
from tqdm import tqdm

from change_retrieval.data import PROCESSED, PairIndex, load_embeddings, load_label_mask
from change_retrieval.patches import EMB_SHAPE, patch_labels


def main():
    index = PairIndex.load()
    n = len(index.ids)
    emb = np.lib.format.open_memmap(PROCESSED / "patch_emb.npy", mode="w+", dtype=np.float16, shape=(n, *EMB_SHAPE))
    before = np.zeros((n, 1024), np.uint8)
    after = np.zeros((n, 1024), np.uint8)
    change = np.zeros((n, 1024), np.float16)
    for i, pid in enumerate(tqdm(index.ids, desc="caching patches")):
        e15, enew = load_embeddings(pid)  # [1024, 32, 32] each
        emb[i, 0] = e15.reshape(1024, -1).T.numpy().astype(np.float16)
        emb[i, 1] = enew.reshape(1024, -1).T.numpy().astype(np.float16)
        before[i], after[i], change[i] = patch_labels(load_label_mask(pid))
    emb.flush()
    np.savez(PROCESSED / "patch_labels.npz", ids=np.array(index.ids), before=before, after=after, change=change)
    print(f"wrote {PROCESSED / 'patch_emb.npy'} {emb.shape} and patch_labels.npz")


if __name__ == "__main__":
    main()
