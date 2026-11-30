"""Fit and scoring time: LDA + prototypes vs the two logistic heads (fold 0, one fit each).

Fit: one fit on the 800 training pairs with fixed hyper-parameters (no tuning; the logistic
weight decay is fixed at 10, the value most often selected). Tuning costs are NOT included here:
run_clustering.py stores the wall time of whole CV runs (field "timing"), where the logistic
model does 5 inner fits + 1-3 outer fits per fold and the clustering rankers 2.

Scoring, per held-out pair, median of --repeats runs after a warm-up:
  compute only     embeddings already in memory (torch tensors)
  with disk read   from the memory-mapped patch cache; this depends on the OS page cache (a
                   cold cache is disk-bound and much slower), so it is reported as measured,
                   with the page cache warmed by the first pass

Usage: uv run python scripts/cluster_speed.py [--repeats 3]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import torch

from change_retrieval.clustering import ClusterFromTo, PatchSample
from change_retrieval.data import ROOT, PairIndex
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups
from change_retrieval.patches import DEVICE, PatchFromTo, PatchStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    torch.manual_seed(0)
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    tr, te = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)[0]
    store = PatchStore()
    sample = PatchSample(store)
    E = {int(i): torch.as_tensor(np.asarray(store.emb[i])) for i in te}
    env = {"device": DEVICE, "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(), "n_test_pairs": len(te)}
    print(env, flush=True)

    def bench(name, m, fit, compute):
        t = time.perf_counter()
        fit()
        tf = time.perf_counter() - t
        m.score(None, te[:20])  # warm-up
        disk, comp = [], []
        for _ in range(args.repeats):
            if hasattr(m, "_cache"):
                m._cache = {}
            t = time.perf_counter()
            m.score(None, te)
            disk.append((time.perf_counter() - t) / len(te))
            t = time.perf_counter()
            for i in te:
                compute(E[int(i)])
            comp.append((time.perf_counter() - t) / len(te))
        r = {"fit_s": tf, "score_ms_per_pair_disk_warm": 1000 * float(np.median(disk)),
             "score_ms_per_pair_compute": 1000 * float(np.median(comp)),
             "runs_disk_ms": [1000 * x for x in disk], "runs_compute_ms": [1000 * x for x in comp]}
        print(f"{name:<20} fit {tf:6.1f} s | score with disk read {r['score_ms_per_pair_disk_warm']:6.1f} ms/pair "
              f"| compute only {r['score_ms_per_pair_compute']:6.2f} ms/pair", flush=True)
        return r

    c = ClusterFromTo(queries, "cluster_lda_proto", top_k=8, beta=2.0, store=store, sample=sample)

    @torch.no_grad()
    def cc(e):
        z0, z1 = c.space.transform(e[0], 0), c.space.transform(e[1], 1)
        s = c.regions.log_member(z0)[:, c.a] + c.regions.log_member(z1)[:, c.b] + 2.0 * 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)[:, None]
        return s.topk(8, 0).values.mean(0)

    res = {"env": env, "lda_proto": bench("LDA + prototypes", c, lambda: c.fit(None, tr, index), cc)}
    p = PatchFromTo(queries, 10.0, top_k=8, store=store)

    @torch.no_grad()
    def pc(e):
        s = p.before.log_proba(e[0])[:, p.a] + p.after.log_proba(e[1])[:, p.b]
        return s.topk(8, 0).values.mean(0)

    res["logistic"] = bench("two logistic heads", p, lambda: p.fit(None, tr, index), pc)
    out = ROOT / "outputs" / f"cluster_speed_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
