"""Dataset statistics of the report (Table I): transition tail, class shares, changed patches,
positives per query per held-out fold.

Usage: uv run python scripts/report_stats.py
"""

import numpy as np

from change_retrieval.data import CLASSES, PROCESSED, PairIndex
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups


def main():
    idx = PairIndex.load()
    allq = idx.all_transitions()
    rel = idx.relevance(allq)
    cnt = rel.sum(0)
    print(f"pairs {len(idx.ids)}, with >=1 transition {(rel.sum(1) > 0).sum()}")
    print(f"transitions {len(allq)}: <3 {(cnt < 3).sum()}, 3-9 {((cnt >= 3) & (cnt < 10)).sum()}, "
          f"10-29 {((cnt >= 10) & (cnt < 30)).sum()}, >=30 {(cnt >= 30).sum()}; median per pair {np.median(rel.sum(1))}")

    z = np.load(PROCESSED / "patch_labels.npz")
    before, after, change = z["before"], z["after"], z["change"].astype(float)
    print(f"patches changed (>50% px) {(change > 0.5).mean():.3f}; pairs with no changed patch {((change > 0.5).sum(1) == 0).mean():.3f}")
    for name, arr in (("2015", before), ("recent", after)):
        u, n = np.unique(arr, return_counts=True)
        print(name, {CLASSES.get(int(k), k): round(100 * v / arr.size, 1) for k, v in zip(u, n)})

    queries = [t for t, n in zip(allq, cnt) if n >= 3]
    R = idx.relevance(queries)
    folds = spatial_folds(spatial_groups(load_coords(idx.ids), 5000.0), 5, 0)
    P = np.array([R[te].sum(0) for _, te in folds])  # [fold, query] held-out positives
    tot = R.sum(0)
    for name, m in (("all", tot >= 3), ("rare", tot < 10), ("common", tot >= 30)):
        x = P[:, m].ravel()
        print(f"positives per query per fold, {name}: median {np.median(x)}, zero {(x == 0).mean():.3f}")


if __name__ == "__main__":
    main()
