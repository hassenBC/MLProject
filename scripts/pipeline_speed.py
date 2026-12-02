"""Speed of the proposed pipeline: logistic + move, change filter at insertion, Meriem's index.

Adding a pair:  read -> 1 - cos per patch -> keep patches above the threshold -> two logistic heads
                and the raw-space move on the kept patches -> TransitionIndex.add with the move
                folded into the 2015 term (lb + beta * move; exact, the move is the same for every
                transition) -> one top-k score per transition, stored.
A query:        read the transition's sorted list.

Ranking-wise this is exactly the filtered logistic + move scan (change_filter.py), so its accuracy
comes from there; this script times it and checks the equality on fold 1. Compared with the same
pipeline without the filter and with the plain scans. Fold 1, the (wd, k, beta) fold 1's inner
split chose for logistic + raw move, median of --repeats runs.

Usage: uv run python -u scripts/pipeline_speed.py [--repeats 3]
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from change_filter import KEEPS, BASE_RUN, one_minus_cos, pool, thresholds  # noqa: E402

from change_retrieval.clustering import PatchSample  # noqa: E402
from change_retrieval.data import ROOT, PairIndex  # noqa: E402
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups  # noqa: E402
from change_retrieval.index import TransitionIndex  # noqa: E402
from change_retrieval.patches import COL, DEVICE, N_CLASSES, PatchStore  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    import run_cv
    from run_clustering import LogisticWithMove

    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    qc = [(COL[a], COL[b]) for a, b in queries]
    tr, te = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)[0]
    te = [int(i) for i in te]
    N = len(te)
    store = PatchStore()
    run_cv._STORE = store
    sample = PatchSample(store)
    p = json.loads((ROOT / BASE_RUN).read_text())["chosen_params"]["patch_from_to_move_raw"][0]
    k, beta = p["k"], p["beta"]
    thr = thresholds(sample, tr)
    t = time.time()
    lm = LogisticWithMove(run_cv, queries, p["wd"], store, sample, 0, spaces=("raw",)).fit(tr, index)
    heads, space = lm.m, lm.spaces["raw"]
    print(f"fitted in {time.time() - t:.0f} s on {DEVICE}; params {p}", flush=True)

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def med(fn, reps=args.repeats):
        fn()
        sync()
        ts = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            sync()
            ts.append(time.perf_counter() - t0)
        return 1000 * float(np.median(ts))

    @torch.no_grad()
    def add_pair(ix, i, th):
        e = np.array(store.emb[i])  # read
        keep = torch.nonzero(one_minus_cos(e) > th).flatten().numpy()
        if len(keep) == 0:
            return
        e = e[:, keep]
        lb = heads.before.log_proba(torch.as_tensor(e[0]))
        la = heads.after.log_proba(torch.as_tensor(e[1]))
        z0, z1 = space.transform(e[0], 0), space.transform(e[1], 1)
        mv = 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)
        ix.add(i, lb + beta * mv[:, None], la)

    def build(th):
        ix = TransitionIndex(N_CLASSES, k=k)
        for i in te:
            add_pair(ix, i, th)
        return ix.finalize()

    out = {"env": {"device": DEVICE, "torch_threads": torch.get_num_threads(), "n_pairs": N, "repeats": args.repeats},
           "params": p, "by_keep": {}}
    for kp in KEEPS:
        r = {}
        r["add_ms_per_pair"] = med(lambda: build(thr[kp]), max(1, args.repeats - 1)) / N
        ix = build(thr[kp])
        r["query_ms"] = float(np.mean([med(lambda a=a, b=b: ix.query(a, b), 50) for a, b in qc[:30]]))
        r["index_bytes_per_pair"] = ix.nbytes() / N
        r["kept_share"] = float(np.mean([(one_minus_cos(np.array(store.emb[i])) > thr[kp]).float().mean() for i in te]))
        # equality check against the filtered scan (change_filter.py's logistic_move_raw)
        with torch.no_grad():
            diffs = []
            for i in te[:40]:
                lb, la, mv = lm.terms(i)
                s = lb[:, lm.m.a.cpu()] + la[:, lm.m.b.cpu()] + beta * mv["raw"][:, None]
                keep = one_minus_cos(np.array(store.emb[i])) > thr[kp]
                ref = pool(s, keep, k)
                got = torch.tensor([ix.query(a, b)[1][ix.query(a, b)[0] == i][0] if (ix.query(a, b)[0] == i).any() else np.nan for a, b in qc])
                ok = torch.isfinite(got)
                diffs.append(float((got[ok] - ref[ok]).abs().max()) if ok.any() else 0.0)
            r["max_abs_diff_vs_filtered_scan"] = max(diffs)
        out["by_keep"][str(kp)] = r
        print(f"keep {kp}: " + ", ".join(f"{a} {b:.4g}" for a, b in r.items()), flush=True)
    # reference: the plain logistic + move scan, nothing stored (read + heads + move on all patches, every query)
    with torch.no_grad():
        a, b = qc[0]

        def scan():
            s = []
            for i in te:
                e = np.array(store.emb[i])
                z0, z1 = space.transform(e[0], 0), space.transform(e[1], 1)
                v = heads.before.log_proba(torch.as_tensor(e[0]))[:, a] + heads.after.log_proba(torch.as_tensor(e[1]))[:, b] \
                    + beta * 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)
                s.append(v.topk(k).values.mean())
            return torch.argsort(torch.stack(s), descending=True)

        out["scan_move_cold_query_ms"] = med(scan, 2)
    print(f"logistic + move scan, nothing stored: {out['scan_move_cold_query_ms']:.0f} ms per query over {N} pairs", flush=True)
    f = ROOT / "outputs" / f"pipeline_speed_{datetime.now():%Y%m%d_%H%M%S}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"saved {f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
