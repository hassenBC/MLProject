"""Fold-0 screening of patch-head variants

Decision metric: the inner-split mAP used by select_params (inside the training folds), never the
held-out fold. The fold-0 test mAP and the heads' accuracy on held-out changed patches are
printed for information only.

Usage: uv run python -u scripts/exploration/screen.py --methods patch_from_to patch_soft ... [--fold 0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_cv import build, select_params, store  # noqa: E402

from change_retrieval.data import PROCESSED, ROOT, PairIndex  # noqa: E402
from change_retrieval.evaluation import fold_metrics, load_coords, query_buckets, spatial_folds, spatial_groups  # noqa: E402


def head_accuracy(model, st, te):
    """Accuracy of the before / after heads on held-out changed patches (majority labels)"""
    hit_b = hit_a = n = 0
    for i in te:
        m = st.changed[i]
        if not m.any():
            continue
        lb, la = model.patch_logprobs(int(i))
        hit_b += (lb.argmax(1).cpu().numpy()[m] == st.before[i][m]).sum()
        hit_a += (la.argmax(1).cpu().numpy()[m] == st.after[i][m]).sum()
        n += m.sum()
    return hit_b / n, hit_a / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", required=True)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.set_num_threads(16)

    index = PairIndex.load()
    feats = dict(np.load(PROCESSED / "features.npz"))
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    Y = index.relevance(queries)
    buckets = query_buckets(Y, queries)
    groups = spatial_groups(load_coords(index.ids))
    tr, te = spatial_folds(groups, 5, 0)[args.fold]
    st = store()

    rows = []
    for name in args.methods:
        t0 = time.time()
        p = select_params(name, queries, feats, index, tr, groups, args.fold)
        inner = select_params.last_inner_map
        model = build(name, queries, p).fit(feats, tr, index)
        ap_q = fold_metrics(model.score(feats, te), Y[te])["AP"]
        acc_b, acc_a = head_accuracy(model, st, te)
        row = {"method": name, "params": p, "inner_mAP": inner, "test_mAP": float(np.nanmean(ap_q)),
               **{f"test_{b}": float(np.nanmean(ap_q[m])) for b, m in buckets.items()},
               "acc_before_changed": float(acc_b), "acc_after_changed": float(acc_a), "minutes": (time.time() - t0) / 60}
        rows.append(row)
        print(f"{name:<20} inner {inner:.4f} | test {row['test_mAP']:.3f} (rare {row['test_rare']:.3f}) | "
              f"acc before {acc_b:.3f} after {acc_a:.3f} | {p} | {row['minutes']:.1f} min", flush=True)

    out = ROOT / "outputs" / f"screen_{datetime.now():%Y%m%d_%H%M%S}{'_' + args.tag if args.tag else ''}.json"
    out.write_text(json.dumps({"fold": args.fold, "rows": rows}, indent=1, default=float))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
