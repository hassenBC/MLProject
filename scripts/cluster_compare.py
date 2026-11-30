"""Paired comparisons between rankers run in the same folds (outputs of run_clustering.py).

For every compared pair (a, b): the mean per-query AP difference a - b with a 95% bootstrap CI
over queries (AP averaged over the folds where the query has held-out positives), per frequency
bucket, the win rate, and the per-fold mAP differences (fold-level spread of the gap).
Also: held-out positives per (fold, query) by bucket, i.e. how many relevant pairs each AP rests on.

Compared pairs: every method vs each --ref, adjacent methods in the mAP ranking of --rank, and
the --pairs list (same regions in another space, same space with other regions).

Usage: uv run python scripts/cluster_compare.py outputs/cluster_cv_shared_X.json [more.json ...]
           [--ref patch_from_to patch_from_to_move_lda ...] [--rank cluster_* ...]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from change_retrieval.data import ROOT
from change_retrieval.evaluation import paired_bootstrap

BUCKETS = ["all", "common", "medium", "rare"]


def load(paths):
    """Merge several result files (must share queries and folds) -> per-fold AP [folds, queries]."""
    ap, meta = {}, None
    for p in paths:
        d = json.loads(Path(p).read_text())
        if "per_fold_AP" not in d:
            raise SystemExit(f"{p}: no per-fold AP (written by an older run_clustering.py)")
        if meta is None:
            meta = d
        assert d["queries"] == meta["queries"] and d["heldout_positives"] == meta["heldout_positives"], f"{p}: other folds"
        for n, v in d["per_fold_AP"].items():
            ap[n] = np.array(v, dtype=float)
    q = len(meta["queries"])
    masks = {"all": np.ones(q, bool)}
    for b, idx in meta["buckets"].items():
        masks[b] = np.zeros(q, bool)
        masks[b][idx] = True
    return ap, masks, np.array(meta["heldout_positives"])


def compare(a, b, ap, masks):
    qa, qb = np.nanmean(ap[a], 0), np.nanmean(ap[b], 0)
    out = {bk: dict(zip(["diff", "lo", "hi", "win"], paired_bootstrap(qa[m], qb[m]))) for bk, m in masks.items()}
    for v in out.values():
        v["significant"] = bool(v["lo"] > 0 or v["hi"] < 0)
    out["per_fold_mAP_diff"] = (np.nanmean(ap[a], 1) - np.nanmean(ap[b], 1)).tolist()
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+")
    p.add_argument("--ref", nargs="*", default=["patch_from_to", "patch_from_to_move_lda", "patch_from_to_move_raw", "cluster_lda_proto"])
    p.add_argument("--rank", nargs="*", default=["cluster_*"], help="patterns; adjacent pairs in their mAP ranking")
    p.add_argument("--pairs", nargs="*", default=[
        # same regions, other space: does the projection help whatever the region shape?
        "cluster_lda_proto:cluster_proto", "cluster_lda_kmeans:cluster_kmeans", "cluster_lda_gmm:cluster_gmm",
        "cluster_nca_proto:cluster_proto", "cluster_pca18_proto:cluster_proto",
        # same space (LDA), other regions
        "cluster_lda_kmeans:cluster_lda_proto", "cluster_lda_gmm:cluster_lda_proto", "cluster_lda_multiproto:cluster_lda_proto"],
        help="extra a:b pairs")
    args = p.parse_args()
    ap, masks, n_pos = load(args.files)
    mAP = {n: float(np.nanmean(np.nanmean(v, 1))) for n, v in ap.items()}

    pos = {}
    for bk, m in masks.items():
        c = n_pos[:, m].ravel()
        pos[bk] = {"median": float(np.median(c)), "share_zero": float((c == 0).mean()),
                   "share_le1": float((c <= 1).mean()), "median_if_scored": float(np.median(c[c > 0]))}
    print("held-out positives per (fold, query):")
    for bk, v in pos.items():
        print(f"  {bk:<7} median {v['median']:.0f}  (scored cells {v['median_if_scored']:.0f})  zero {v['share_zero']:.0%}  <=1 {v['share_le1']:.0%}")

    pairs = [(n, r) for r in args.ref if r in ap for n in ap if n != r]
    ranked = sorted({n for n in ap for pat in args.rank if fnmatch.fnmatch(n, pat)}, key=lambda n: -mAP[n])
    pairs += [(ranked[i], ranked[i + 1]) for i in range(len(ranked) - 1) if (ranked[i], ranked[i + 1]) not in pairs]
    pairs += [tuple(x.split(":")) for x in args.pairs if tuple(x.split(":")) not in pairs and all(n in ap for n in x.split(":"))]
    res = {f"{a} - {b}": compare(a, b, ap, masks) for a, b in pairs}

    print("\nmAP: " + ", ".join(f"{n} {mAP[n]:.3f}" for n in sorted(mAP, key=lambda n: -mAP[n])))
    print(f"\n{'a - b':<56}" + "".join(f"{bk:>24}" for bk in BUCKETS) + "   per-fold mAP diff")
    for k, v in res.items():
        cells = "".join(f"{v[bk]['diff']:+.3f} [{v[bk]['lo']:+.3f},{v[bk]['hi']:+.3f}]{'*' if v[bk]['significant'] else ' '}" for bk in BUCKETS)
        print(f"{k:<56}{cells}   {' '.join(f'{x:+.3f}' for x in v['per_fold_mAP_diff'])}")
    print("(* = 95% CI excludes 0)")

    out = ROOT / "outputs" / f"cluster_compare_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"files": args.files, "mAP": mAP, "heldout_positives": pos, "pairs": res}, indent=1))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
