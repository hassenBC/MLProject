"""Every speed number in one job: fitting, adding a pair, one query, storage. Fold 1, 200 pairs.

Rules that make the rows comparable:
  - one process, one node; nothing is a sum of separately timed steps;
  - every "read" is np.load of one file per pair (page cache warm), full or with only the patches
    the motion filter keeps, so filtered and unfiltered methods pay for reading the same way;
  - adding a pair = the whole chain from read to the sorted lists (or to the cached terms);
  - the same 20 queries for every method; median of --repeats runs (3 for cold scans).
Index lookups are timed as the mean of LOOKUP_LOOP back-to-back calls (perf_counter_ns), since a
single lookup is below the timer's resolution. Scaling: databases of 1k-50k pairs resampled from the
200 test pairs (timing only), scanned from stored per-patch terms on the GPU, and the transition index
(top_m = 10) rebuilt at each size.
Settings: k = 8, beta = 2, tau = 4 for scans and hard cells; soft regions use the tuned settings of
fold 1 (F = 3) and fold 5 (F = 10); logistic wd = 1. Motion filter: 90% of changed patches kept.

Usage: uv run python -u scripts/speed_all.py
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from change_filter import one_minus_cos, thresholds
from change_retrieval.clustering import ClusterFromTo, PatchSample
from change_retrieval.data import ROOT, PairIndex
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups
from change_retrieval.index import TransitionIndex
from change_retrieval.patches import COL, DEVICE, N_CLASSES, PatchFromTo, PatchStore
from cluster_index import Cells
from cluster_index_soft import OFFDIAG, SoftRegions, build, pair_scores
from cluster_soft_speed import med, sync

C, K, BETA, TAU = N_CLASSES, 8, 2.0, 4.0
SOFT_RUN = "outputs/cluster_index_soft_20261202_133034.json"
EMPTY = (np.empty(0, np.int32), np.empty(0, np.float32))
LOOKUP_LOOP = 20_000
SIZES = (1000, 5000, 20000, 50000)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()
    R = args.repeats
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    ab = [(COL[a], COL[b]) for a, b in queries][:: max(1, len(queries) // 20)][:20]
    tr, te = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)[0]
    te = [int(i) for i in te]
    N, row = len(te), {int(i): j for j, i in enumerate(te)}
    store = PatchStore()
    sample = PatchSample(store)
    out = {"env": {"device": DEVICE, "threads": torch.get_num_threads(), "host": os.uname().nodename, "n_pairs": N, "n_queries": len(ab), "repeats": R},
           "fit_s": {}, "add_ms_per_pair": {}, "query_ms": {}, "bytes_per_pair": {}, "listed_share": {}}
    print(out["env"], flush=True)

    def fit_time(name, fn, n=2):
        ts = []
        for _ in range(n):
            sync()
            t = time.perf_counter()
            r = fn()
            sync()
            ts.append(time.perf_counter() - t)
        out["fit_s"][name] = ts
        print(f"fit {name}: {[round(x, 1) for x in ts]} s", flush=True)
        return r

    chosen = json.loads((ROOT / SOFT_RUN).read_text())["extra"]["S4_neighbour_support"]["chosen"]
    c = fit_time("clustering: LDA + centres", lambda: ClusterFromTo(queries, "cluster_lda_proto", top_k=K, beta=BETA, store=store, sample=sample).fit(None, tr, index))
    h = fit_time("baseline: two logistic heads", lambda: PatchFromTo(queries, 1.0, top_k=K, store=store).fit(None, tr, index))
    sp, rg = c.space, c.regions
    X, y, date, _ = sample.points(np.asarray(tr), 120_000, 0)
    Z = sp.transform_many(X, date)
    del X
    hard = {n: fit_time(f"hard cells {n} (after LDA)", lambda n=n: Cells("kmeans", n).fit(Z.cpu(), y, C)) for n in (512, 1024)}
    soft = {f: fit_time(f"soft regions, fold {f} settings (after LDA)", lambda f=f: SoftRegions(chosen[f - 1]["regions"]).fit(Z, y)) for f in (1, 5)}

    thr = thresholds(sample, tr)[0.90]
    tmp = Path(tempfile.mkdtemp(prefix="speed_all_"))
    kept = []
    for i in te:
        e = np.array(store.emb[i])
        keep = (one_minus_cos(e) > thr).numpy()
        kept.append(keep.mean())
        np.save(tmp / f"{i}_full.npy", e)
        np.save(tmp / f"{i}_kept.npy", np.ascontiguousarray(e[:, keep]))
    out["motion_filter_kept_share"] = float(np.mean(kept))

    def load(i, v="full"):
        return np.load(tmp / f"{i}_{v}.npy")

    def project(e):
        return sp.transform(e[0], 0), sp.transform(e[1], 1)

    def clu(e):  # clustering terms: memberships of both dates + beta * log move
        z0, z1 = project(e)
        return rg.log_member(z0), rg.log_member(z1), BETA * 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)

    def log(e):  # baseline terms (no move)
        a, b = h.before.log_proba(torch.as_tensor(e[0])), h.after.log_proba(torch.as_tensor(e[1]))
        return a, b, torch.zeros(len(a), device=a.device)

    def q_time(fn, reps):
        return float(np.mean([med(lambda a=a, b=b: fn(a, b), reps) for a, b in ab]))

    def q_loop(fn, n=LOOKUP_LOOP):  # ms per call, averaged over n back-to-back calls per query
        per = []
        for a, b in ab:
            fn(a, b)
            t = time.perf_counter_ns()
            for _ in range(n):
                fn(a, b)
            per.append((time.perf_counter_ns() - t) / n / 1e6)
        return float(np.mean(per))

    def order(s):
        return torch.argsort(s, descending=True).cpu().numpy()

    def record(name, **kw):
        for k, v in kw.items():
            out[k][name] = v
        print(name, {k: round(v, 5) for k, v in kw.items()}, flush=True)

    with torch.no_grad():
        # ---- scans: cold and cached, with and without the motion filter
        cached = {}
        for nm, terms in (("clustering scan", clu), ("baseline scan", log)):
            for v in ("full", "kept"):
                tag = nm + (" + motion filter" if v == "kept" else "")

                def cold(a, b, rows=te):
                    s = []
                    for i in rows:
                        m0, m1, mv = terms(load(i, v))
                        x = m0[:, a] + m1[:, b] + mv
                        s.append(x.topk(min(K, len(x))).values.mean())
                    return order(torch.stack(s)) if s else None

                nbytes = float(np.mean([(tmp / f"{i}_{v}.npy").stat().st_size for i in te]))
                record(tag + ", nothing stored", query_ms=q_time(cold, 3), bytes_per_pair=nbytes)
                if v == "full":
                    T = [terms(load(i)) for i in te]
                    M0, M1, MV = (torch.stack([t[j] for t in T]) for j in range(3))
                    cached[nm] = (M0, M1, MV)
                    record(tag + ", terms cached", add_ms_per_pair=med(lambda: [terms(load(i)) for i in te], R) / N,
                           query_ms=q_time(lambda a, b: order((M0[:, :, a] + M1[:, :, b] + MV).topk(K, 1).values.mean(1)), R),
                           bytes_per_pair=float((39 if nm[0] == "c" else 38) * 1024 * 4))

                    if nm == "clustering scan":
                        cold_rows = cold
        out["filter_cost_ms_per_pair"] = (med(lambda: [one_minus_cos(load(i)) for i in te], R) - med(lambda: [load(i) for i in te], R)) / N

        # ---- indexes
        def hard_lists(cl):
            hits = {}
            for i in te:
                z0, z1 = (z.cpu() for z in project(load(i)))
                l0, l1 = cl.label[cl.assign(z0)], cl.label[cl.assign(z1)]
                ok = (l0 >= 0) & (l1 >= 0) & (l0 != l1) & ((z1 - z0).norm(dim=1) > TAU)
                u, n = torch.unique((l0 * C + l1)[ok], return_counts=True)
                for t, m in zip(u.tolist(), n.tolist()):
                    r = hits.setdefault(t, ([], []))
                    r[0].append(i)
                    r[1].append(m)
            return {t: tuple(np.asarray(x, np.int32)[np.argsort(-np.asarray(m), kind="stable")] for x in (a, m)) for t, (a, m) in hits.items()}

        def soft_lists(f):
            ch, reg, tops = chosen[f - 1], soft[f], []
            for i in te:
                z0, z1 = project(load(i))
                lm = 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)
                tops.append(build(reg, {i: (reg.assign(z0), reg.assign(z1))}, {i: lm}, [i], ch["beta"], ch["tau"], ch["F"], ch["gamma"])[0])
            S, listed = pair_scores(torch.cat(tops), torch.arange(C * C, device=DEVICE), ch["k"])
            res = {}
            for t in torch.nonzero(OFFDIAG).flatten().tolist():
                r = np.flatnonzero(listed[:, t])
                if len(r):
                    r = r[np.argsort(-S[r, t], kind="stable")]
                    res[t] = (np.asarray(te, np.int32)[r], S[r, t].astype(np.float32))
            return res

        def meriem_lists(top_m):
            ix = TransitionIndex(C, k=K, top_m=top_m)
            for i in te:
                a, b, _ = log(load(i))
                ix.add(i, a, b)
            return {a * C + b: v for (a, b), v in ix.finalize().lists.items()}

        builders = {"hard cells 512": lambda: hard_lists(hard[512]), "hard cells 1024": lambda: hard_lists(hard[1024]),
                    "soft regions, F=3": lambda: soft_lists(1), "soft regions, F=10": lambda: soft_lists(5),
                    "Meriem's index, top_m=10": lambda: meriem_lists(10), "Meriem's index, all": lambda: meriem_lists(None)}
        L = {}
        for n, fn in builders.items():
            add = med(fn, R) / N
            L[n] = fn()
            record(n, add_ms_per_pair=add, query_ms=q_loop(lambda a, b, l=L[n]: [x[:10].copy() for x in l.get(a * C + b, EMPTY)]),
                   bytes_per_pair=8 * sum(len(v[0]) for v in L[n].values()) / N,
                   listed_share=float(np.mean([len(L[n].get(a * C + b, EMPTY)[0]) / N for a, b in ab])))

        # ---- D: hard cells 1024, then the clustering score on the listed pairs
        l = L["hard cells 1024"]
        M0, M1, MV = cached["clustering scan"]

        def d_cold(a, b):
            r, s = l.get(a * C + b, EMPTY)[0], []
            for i in r:
                m0, m1, mv = clu(load(int(i)))
                s.append((m0[:, a] + m1[:, b] + mv).topk(K).values.mean())
            return r[order(torch.stack(s))] if s else r

        def d_cached(a, b):
            r = l.get(a * C + b, EMPTY)[0]
            j = torch.as_tensor([row[int(i)] for i in r], dtype=torch.long, device=M0.device)
            return r[order((M0[j, :, a] + M1[j, :, b] + MV[j]).topk(K, 1).values.mean(1))] if len(r) else r

        record("D: hard cells 1024 + clustering rerank, nothing cached", query_ms=q_time(d_cold, 3))
        record("D: hard cells 1024 + clustering rerank, terms cached", query_ms=q_time(d_cached, R))

        # ---- scaling: stored-term scans vs index lookups, databases resampled from the test pairs
        rng, out["scaling"] = np.random.default_rng(0), []
        for n_db in SIZES:
            draw = rng.integers(0, N, n_db)
            r = {"N": n_db}
            for nm, (A, B, V) in cached.items():
                d = torch.as_tensor(draw, device=A.device)
                A2, B2, V2 = A[d], B[d], V[d]
                r[nm + ", terms cached: query_ms"] = q_time(lambda a, b: order((A2[:, :, a] + B2[:, :, b] + V2).topk(K, 1).values.mean(1)), R)
                r[nm + ", terms cached: MB"] = n_db * (39 if nm[0] == "c" else 38) * 1024 * 4 / 1e6
                del A2, B2, V2
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            A, B, _ = cached["baseline scan"]
            ix = TransitionIndex(C, k=K, top_m=10)
            t = time.perf_counter()
            for rr, j in enumerate(draw.tolist()):
                ix.add(rr, A[j], B[j])
            lists = {a * C + b: v for (a, b), v in ix.finalize().lists.items()}
            r["index top_m=10: build_s"] = time.perf_counter() - t
            r["index top_m=10: query_ms"] = q_loop(lambda a, b: [x[:10].copy() for x in lists.get(a * C + b, EMPTY)])
            r["index top_m=10: MB"] = 8 * sum(len(v[0]) for v in lists.values()) / 1e6
            out["scaling"].append(r)
            print("scaling", {k: round(v, 5) for k, v in r.items()}, flush=True)
    for f in tmp.iterdir():
        f.unlink()
    tmp.rmdir()
    p = ROOT / "outputs" / f"speed_all_{DEVICE}_{datetime.now():%Y%m%d_%H%M%S}.json"
    p.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    print(f"saved {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
