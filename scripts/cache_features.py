"""Compute pooled pair descriptors from the dense embeddings once, so experiments run in seconds.

Writes data/processed/features.npz with arrays keyed as in `features.pair_descriptor`
(each [n_pairs, ...]) plus "ids", in the row order of pairs.json.

Usage: uv run python scripts/cache_features.py
"""

from __future__ import annotations

import numpy as np
import torch
from tqdm import tqdm

from change_retrieval.data import PROCESSED, PairIndex, load_embeddings
from change_retrieval.features import pair_descriptor


def main():
    index = PairIndex.load()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out: dict[str, list] = {}
    for pid in tqdm(index.ids, desc=f"pooling on {device}"):
        e1, e2 = (e.to(device) for e in load_embeddings(pid))
        for k, v in pair_descriptor(e1, e2).items():
            out.setdefault(k, []).append(v.cpu().numpy())
    arrays = {k: np.stack(v) for k, v in out.items()}
    np.savez(PROCESSED / "features.npz", ids=np.array(index.ids), **arrays)
    print({k: v.shape for k, v in arrays.items()})


if __name__ == "__main__":
    main()
