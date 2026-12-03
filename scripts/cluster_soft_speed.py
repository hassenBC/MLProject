"""Speed of the soft-region index, like for like with hard cells, Meriem's index and the scans.

Fold 1, its held-out pairs, one process. Adding a pair is timed END TO END (read the embeddings,
project, find regions, weight, file, pool, build the sorted lists), so nothing is summed across
machines; the steps are also timed one by one. Soft-region settings: the S4 choice of every fold in
--run (they differ in F, gamma, regions), all timed on fold 1's pairs.
Queries: fetch a stored list; fetch it and copy out every entry; the scans cold and cached.
Checks: the lists hold the scores of cluster_index_soft.pair_scores, and the mAP on fold 1.

Usage: uv run python -u scripts/cluster_soft_speed.py [--repeats 5]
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
from change_retrieval.evaluation import fold_metrics, load_coords, spatial_folds, spatial_groups
from change_retrieval.index import MISSING, TransitionIndex
from change_retrieval.patches import COL, DEVICE, N_CLASSES, PatchFromTo, PatchStore
from cluster_index import Cells
from cluster_index_soft import OFFDIAG, SoftRegions, build, pair_scores

C = N_CLASSES
K, BETA, TAU = 8, 2.0, 4.0  # scans and hard cells, as in cluster_index_speed.py


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def med(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--run", default="outputs/cluster_index_soft_20261202_133034.json")
    args = ap.parse_args()
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    cols = [COL[a] * C + COL[b] for a, b in queries]
    qcol = torch.tensor(cols, device=DEVICE)
    tr, te = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)[0]
    Y = index.relevance(queries)[te]
    te = [int(i) for i in te]
    N = len(te)
    store = PatchStore()
    sample = PatchSample(store)
    env = {"device": DEVICE, "torch_threads": torch.get_num_threads(), "host": os.uname().nodename, "n_pairs": N, "repeats": args.repeats}
    print(env, flush=True)
    chosen = json.loads((ROOT / args.run).read_text())["extra"]["S4_neighbour_support"]["chosen"]

    c = ClusterFromTo(queries, "cluster_lda_proto", top_k=K, beta=BETA, store=store, sample=sample).fit(None, tr, index)
    sp, rg = c.space, c.regions
    X, y, date, _ = sample.points(np.asarray(tr), 120_000, 0)
    Z = sp.transform_many(X, date)
    del X
    regs = {k: SoftRegions(k).fit(Z, y) for k in sorted({ch["regions"] for ch in chosen})}
    hard = Cells("kmeans", 512).fit(Z.cpu(), y, C)
    heads = PatchFromTo(queries, 1.0, top_k=K, store=store).fit(None, tr, index)
    print("models fitted", flush=True)
    out = {"env": env, "steps_ms_per_pair": {}, "add_ms_per_pair": {}, "query_ms": {}, "soft": []}
    R = args.repeats

    def read(i):
        return np.array(store.emb[i])

    def project(e):
        return sp.transform(e[0], 0), sp.transform(e[1], 1)

    with torch.no_grad():
        E = {i: read(i) for i in te}
        ZZ = {i: project(E[i]) for i in te}
        st = out["steps_ms_per_pair"]
        st["read"] = med(lambda: [read(i) for i in te], R) / N
        st["project"] = med(lambda: [project(E[i]) for i in te], R) / N

        # ---- soft-region index, end to end
        def soft_index(ch):
            reg, tops = regs[ch["regions"]], []
            for i in te:
                z0, z1 = project(read(i))
                lm = 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)
                tops.append(build(reg, {i: (reg.assign(z0), reg.assign(z1))}, {i: lm}, [i], ch["beta"], ch["tau"], ch["F"], ch["gamma"])[0])
            tops = torch.cat(tops)
            S, listed = pair_scores(tops, torch.arange(C * C, device=DEVICE), ch["k"])
            lists = {}
            for t in torch.nonzero(OFFDIAG).flatten().tolist():
                r = np.flatnonzero(listed[:, t])
                if len(r):
                    o = r[np.argsort(-S[r, t], kind="stable")]
                    lists[t] = (np.asarray(te, np.int32)[o], S[o, t].astype(np.float32))
            return lists, tops

        empty = (np.empty(0, np.int32), np.empty(0, np.float32))
        row = {i: j for j, i in enumerate(te)}

        def list_times(lists):
            fetch = float(np.mean([med(lambda t=t: lists.get(t, empty), 200) for t in cols]))
            copy = float(np.mean([med(lambda t=t: [a.copy() for a in lists.get(t, empty)], 200) for t in cols]))
            return {"fetch_ms": fetch, "fetch_and_copy_all_ms": copy,
                    "listed_share": float(np.mean([len(lists.get(t, empty)[0]) / N for t in cols])),
                    "bytes_per_pair": 8 * sum(len(v[0]) for v in lists.values()) / N}

        for f, ch in enumerate(chosen):
            lists, tops = soft_index(ch)
            S = np.full((N, len(cols)), MISSING)
            for q, t in enumerate(cols):
                r, s = lists.get(t, empty)
                S[[row[int(x)] for x in r], q] = s
            ref, _ = pair_scores(tops, qcol, ch["k"])
            reg = regs[ch["regions"]]
            rr = {i: (reg.assign(ZZ[i][0]), reg.assign(ZZ[i][1])) for i in te}
            lm = {i: 0.5 * torch.log((ZZ[i][1] - ZZ[i][0]).pow(2).sum(1) + 1e-6) for i in te}
            r = {"from_fold": f + 1, "config": ch,
                 "add_ms_per_pair": med(lambda: soft_index(ch), R) / N,
                 "assign_ms": med(lambda: [(reg.assign(ZZ[i][0]), reg.assign(ZZ[i][1])) for i in te], R) / N,
                 "weight_file_ms": med(lambda: build(reg, rr, lm, te, ch["beta"], ch["tau"], ch["F"], ch["gamma"]), R) / N,
                 **list_times(lists), "max_diff_vs_accuracy_code": float(np.abs(S - ref).max()),
                 "mAP_on_fold1": float(np.nanmean(fold_metrics(S, Y)["AP"]))}
            out["soft"].append(r)
            print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

        # ---- hard cells (A, 512, tau 4), end to end
        def hard_index():
            hits = {}
            for i in te:
                z0, z1 = (z.cpu() for z in project(read(i)))
                l0, l1 = hard.label[hard.assign(z0)], hard.label[hard.assign(z1)]
                ok = (l0 >= 0) & (l1 >= 0) & (l0 != l1) & ((z1 - z0).norm(dim=1) > TAU)
                u, n = torch.unique((l0 * C + l1)[ok], return_counts=True)
                for t, m in zip(u.tolist(), n.tolist()):
                    hits.setdefault(t, ([], []))
                    hits[t][0].append(i)
                    hits[t][1].append(m)
            res = {}
            for t, (a, m) in hits.items():
                o = np.argsort(-np.asarray(m), kind="stable")
                res[t] = (np.asarray(a, np.int32)[o], np.asarray(m, np.int32)[o])
            return res

        # ---- Meriem's index (two logistic heads, all 342 transitions), end to end
        def meriem_index():
            ix = TransitionIndex(C, k=K)
            for i in te:
                e = read(i)
                ix.add(i, heads.before.log_proba(torch.as_tensor(e[0])), heads.after.log_proba(torch.as_tensor(e[1])))
            return ix.finalize()

        def member(i, e):
            z0, z1 = project(e)
            return rg.log_member(z0), rg.log_member(z1), 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)

        out["add_ms_per_pair"] = {"hard_cells_512": med(hard_index, R) / N, "meriem": med(meriem_index, R) / N,
                                  "cache_memberships": med(lambda: [member(i, read(i)) for i in te], R) / N}
        out["query_ms"]["hard_cells_512"] = list_times(hard_index())
        mi = meriem_index()
        out["query_ms"]["meriem"] = list_times({a * C + b: v for (a, b), v in mi.lists.items()})

        # ---- clustering scans
        MB = [member(i, E[i]) for i in te]
        M0, M1, MV = (torch.stack([m[j] for m in MB]) for j in range(3))

        def cold(a, b):
            s = []
            for i in te:
                m0, m1, mv = member(i, read(i))
                s.append((m0[:, a] + m1[:, b] + BETA * mv).topk(K).values.mean())
            return torch.argsort(torch.stack(s), descending=True).cpu()

        ab = [divmod(t, C) for t in cols]
        out["query_ms"]["scan_cold"] = float(np.mean([med(lambda a=a, b=b: cold(a, b), 1) for a, b in ab[:5]]))
        out["query_ms"]["scan_cached"] = float(np.mean([med(lambda a=a, b=b: torch.argsort(
            (M0[:, :, a] + M1[:, :, b] + BETA * MV).topk(K, 1).values.mean(1), descending=True).cpu(), R) for a, b in ab]))
    print(json.dumps({k: out[k] for k in ("steps_ms_per_pair", "add_ms_per_pair", "query_ms")}, indent=1), flush=True)
    p = ROOT / "outputs" / f"cluster_soft_speed_{DEVICE}_{datetime.now():%Y%m%d_%H%M%S}.json"
    p.write_text(json.dumps(out, indent=1))
    print(f"saved {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
