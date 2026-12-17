"""Cache patch-level embeddings and labels for the patch classifiers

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
