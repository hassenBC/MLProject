"""Cross-validated evaluation of change-retrieval rankers.

Protocol
- Database: the pairs of one held-out fold. Query: a transition. Relevant: the pair contains it.
- Folds are spatial: tiles within `link_m` metres (single linkage) share a group and always land
  in the same fold, so neighbouring tiles cannot leak between train and test.
- The query set is fixed globally (transitions with >= `min_total` positives in the whole
  dataset) and split into frequency buckets. Per fold, a query is scored only if the held-out
  fold contains >= 1 positive; per-fold mAP is the mean over those queries.
- We report mean +- std over folds, per bucket.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from sklearn.model_selection import GroupKFold

from .data import PROCESSED, Transition
from .metrics import average_precision, precision_recall_at_k

BUCKETS = {"common": (30, 10**9), "medium": (10, 29), "rare": (3, 9)}


def load_coords(ids: list[str]) -> np.ndarray:
    raw = np.loadtxt(PROCESSED / "coords.csv", delimiter=",", skiprows=1, dtype=str)
    lookup = {r[0]: (float(r[1]), float(r[2])) for r in raw}
    return np.array([lookup[i] for i in ids])


def spatial_groups(xy: np.ndarray, link_m: float = 5000.0) -> np.ndarray:
    """Single-linkage clusters: any two tiles closer than link_m end up in the same group."""
    return fcluster(linkage(xy, "single"), link_m, "distance")


def spatial_folds(groups: np.ndarray, k: int = 5, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold over randomly relabelled groups (GroupKFold itself is deterministic)."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(groups.max() + 1)
    g = perm[groups]
    return [(tr, te) for tr, te in GroupKFold(n_splits=k).split(np.zeros(len(g)), groups=g)]


def query_buckets(Y: np.ndarray, queries: list[Transition]) -> dict[str, np.ndarray]:
    """Boolean masks over queries, by total number of positive pairs."""
    n = Y.sum(0)
    return {b: (n >= lo) & (n <= hi) for b, (lo, hi) in BUCKETS.items()}


def fold_metrics(S: np.ndarray, Y: np.ndarray, k: int = 10) -> dict[str, np.ndarray]:
    """Per-query AP, P@k, R@k on one fold (NaN where the fold has no positive)."""
    nq = Y.shape[1]
    ap, p, r = np.full(nq, np.nan), np.full(nq, np.nan), np.full(nq, np.nan)
    for q in range(nq):
        if Y[:, q].any():
            ap[q] = average_precision(S[:, q], Y[:, q])
            p[q], r[q] = precision_recall_at_k(S[:, q], Y[:, q], k)
    return {"AP": ap, f"P@{k}": p, f"R@{k}": r, "prevalence": np.where(Y.any(0), Y.mean(0), np.nan)}


@dataclass
class CVResult:
    name: str
    per_fold: list[dict[str, np.ndarray]] = field(default_factory=list)

    def summary(self, buckets: dict[str, np.ndarray]) -> dict[str, dict[str, tuple[float, float]]]:
        """{bucket: {metric: (mean over folds, std over folds)}}; 'all' = union of buckets."""
        out = {}
        masks = {"all": np.any(np.stack(list(buckets.values())), 0), **buckets}
        for b, m in masks.items():
            out[b] = {}
            for metric in self.per_fold[0]:
                vals = [np.nanmean(f[metric][m]) if np.isfinite(f[metric][m]).any() else np.nan for f in self.per_fold]
                out[b][metric] = (float(np.nanmean(vals)), float(np.nanstd(vals)))
        return out
