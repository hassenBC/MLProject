"""Nearest-centroid accuracy of the patches, raw vs LDA space

Usage: uv run python scripts/cluster_accuracy.py
"""

import torch

from change_retrieval.clustering import ClusterFromTo
from change_retrieval.data import PairIndex
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups
from change_retrieval.patches import PatchStore


def main():
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    folds = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)
    store = PatchStore()
    for method in ("cluster_proto", "cluster_lda_proto"):
        hits = total = 0
        for tr, te in folds:
            m = ClusterFromTo(queries, method, store=store).fit(None, tr, index)
            with torch.no_grad():
                for i in te:
                    lm0, lm1, _ = m.patch_terms(int(i))
                    hits += int((lm0.argmax(1).numpy() == store.before[i]).sum())
                    hits += int((lm1.argmax(1).numpy() == store.after[i]).sum())
                    total += 2 * len(lm0)
        print(f"{method}: nearest-centroid accuracy {hits / total:.3f}")


if __name__ == "__main__":
    main()
