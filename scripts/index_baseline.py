"""Meriem's transition index on the folds of the clustering runs, for paired comparisons.

Same class (change_retrieval.index.TransitionIndex) as run_index.py, for every top_m it reports.
The logistic heads are refitted per fold with the (wd, k) that fold's inner split chose in the
baseline run (patch_from_to), so nothing is tuned here. Writes per-fold AP in the format of
cluster_compare.py.

Usage: uv run python -u scripts/index_baseline.py
"""

from __future__ import annotations

import json
from datetime import datetime

import numpy as np
import torch

from change_retrieval.data import ROOT, PairIndex, transition_name
from change_retrieval.evaluation import CVResult, fold_metrics, load_coords, query_buckets, spatial_folds, spatial_groups
from change_retrieval.index import MISSING, TransitionIndex
from change_retrieval.patches import COL, N_CLASSES, PatchFromTo, PatchStore

BASE_RUN = "outputs/cluster_cv_shared_20261130_140415.json"


def main():
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    qc = [(COL[a], COL[b]) for a, b in queries]
    Y = index.relevance(queries)
    buckets = query_buckets(Y, queries)
    folds = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)
    store = PatchStore()
    chosen = json.loads((ROOT / BASE_RUN).read_text())["chosen_params"]["patch_from_to"]
    res, size, recall, listed_share = {}, {}, {}, {}
    for f, (tr, te) in enumerate(folds):
        p = chosen[f]
        m = PatchFromTo(queries, p["wd"], top_k=p["k"], store=store).fit(None, tr, index)
        with torch.no_grad():
            lp = [m.patch_logprobs(int(i)) for i in te]
        for top_m in (None, 10, 5, 3, 1):
            n = f"meriem_top{top_m or 'all'}"
            ix = TransitionIndex(N_CLASSES, k=p["k"], top_m=top_m)
            for i, (lb, la) in zip(te, lp):
                ix.add(int(i), lb, la)
            ix.finalize()
            S = ix.score_matrix(np.asarray(te), qc)
            listed, has = S > MISSING, Y[te].any(0)
            res.setdefault(n, CVResult(n)).per_fold.append(fold_metrics(S, Y[te]))
            size.setdefault(n, []).append(ix.nbytes() / len(te))
            recall.setdefault(n, []).append(float(((listed & Y[te]).sum(0)[has] / Y[te].sum(0)[has]).mean()))
            listed_share.setdefault(n, []).append(float(listed[:, has].mean()))
        print(f"fold {f + 1}: " + "  ".join(f"{n} {np.nanmean(r.per_fold[-1]['AP']):.3f}" for n, r in res.items()), flush=True)
    summary = {n: r.summary(buckets) for n, r in res.items()}
    for n, s in summary.items():
        print(f"{n:<16} mAP {s['all']['AP'][0]:.3f} common {s['common']['AP'][0]:.3f} medium {s['medium']['AP'][0]:.3f} rare {s['rare']['AP'][0]:.3f}"
              f"  recall {np.mean(recall[n]):.3f}  listed {np.mean(listed_share[n]):.2f}  {np.mean(size[n]):.0f} B/pair", flush=True)
    out = ROOT / "outputs" / f"index_baseline_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({
        "params_from": BASE_RUN, "queries": [[*q, transition_name(q), int(n)] for q, n in zip(queries, Y.sum(0))],
        "buckets": {b: np.flatnonzero(m).tolist() for b, m in buckets.items()},
        "heldout_positives": np.stack([Y[t].sum(0) for _, t in folds]).tolist(),
        "summary": summary, "bytes_per_pair": size, "recall": recall, "listed_share": listed_share,
        "per_fold_AP": {n: [x["AP"].tolist() for x in r.per_fold] for n, r in res.items()}}, indent=1, default=float))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
