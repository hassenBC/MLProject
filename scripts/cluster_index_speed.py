"""Speed of index retrieval vs scanning, like for like (same machine, same fold, same pairs).

Fold 1: models fitted once on the training pairs with fixed settings (no tuning), then timed on
the held-out pairs. Every time is the median of --repeats runs after a warm-up.

Offline, per new pair (what it costs to add a pair to the database):
  read          embeddings of both dates from the memory-mapped cache (warm page cache)
  heads         two logistic heads on both dates (logistic scan, Meriem's index, D)
  meriem_add    Meriem's TransitionIndex.add: all 342 transition scores (after the heads)
  lda_project   18-d LDA projection of both dates
  proto_member  LDA-proto soft memberships + move (after the projection)
  A_assign      nearest of K cells, both dates, + filing the hits (after the projection)
  C_hash        12 LSH sign checks, both dates, + filing (after the projection)

Per query over the N held-out pairs (what one new query costs):
  scan_*_cold   nothing precomputed: read + model on every pair, then rank
  scan_*_warm   per-patch terms kept in memory: score and rank only
  meriem / A    read the query's sorted list
  D_warm/cold   read A's list, then score only the listed pairs (terms in memory / recomputed)

Storage per pair: bytes the method keeps per pair to answer queries.

Usage: uv run python scripts/cluster_index_speed.py [--repeats 5] [--queries 30]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cluster_index import Cells  # noqa: E402

from change_retrieval.clustering import ClusterFromTo, PatchSample  # noqa: E402
from change_retrieval.data import ROOT, PairIndex  # noqa: E402
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups  # noqa: E402
from change_retrieval.index import TransitionIndex  # noqa: E402
from change_retrieval.patches import COL, DEVICE, N_CLASSES, PatchFromTo, PatchStore  # noqa: E402

K, BETA, TAU = 8, 2.0, 4.0


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def med(fn, reps):
    fn()
    sync()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        sync()
        ts.append(time.perf_counter() - t)
    return 1000 * float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--queries", type=int, default=30, help="queries timed (the first n), per-query mean")
    ap.add_argument("--wd", type=float, default=1.0)
    args = ap.parse_args()
    torch.manual_seed(0)
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    qc = [(COL[a], COL[b]) for a, b in queries][: args.queries]
    tr, te = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)[0]
    te = [int(i) for i in te]
    N = len(te)
    store = PatchStore()
    sample = PatchSample(store)
    env = {"device": DEVICE, "torch_threads": torch.get_num_threads(), "cpu_count": os.cpu_count(), "n_pairs": N,
           "n_queries_timed": len(qc), "repeats": args.repeats}
    print(env, flush=True)

    t = time.time()
    c = ClusterFromTo(queries, "cluster_lda_proto", top_k=K, beta=BETA, store=store, sample=sample).fit(None, tr, index)
    sp, reg = c.space, c.regions
    X, y, date, _ = sample.points(np.asarray(tr), 120_000, 0)
    Ztr = sp.transform_many(X, date).cpu()
    del X
    cells = {f"A_{n}": Cells("kmeans", n).fit(Ztr, y, N_CLASSES) for n in (512, 1024)}
    cells["C_12"] = Cells("lsh", 12).fit(Ztr, y, N_CLASSES)
    print(f"LDA-proto + cells fitted ({time.time() - t:.0f} s)", flush=True)
    t = time.time()
    p = PatchFromTo(queries, args.wd, top_k=K, store=store).fit(None, tr, index)
    print(f"logistic heads fitted ({time.time() - t:.0f} s)", flush=True)

    E = {i: np.array(store.emb[i]) for i in te}  # in RAM for the compute-only steps
    off = {}

    # ---------------- offline, per pair
    off["read"] = med(lambda: [np.array(store.emb[i]) for i in te], args.repeats) / N  # np.array copies: a real read
    with torch.no_grad():
        off["heads"] = med(lambda: [(p.before.log_proba(torch.as_tensor(E[i][0])), p.after.log_proba(torch.as_tensor(E[i][1]))) for i in te], args.repeats) / N
        LP = {i: (p.before.log_proba(torch.as_tensor(E[i][0])), p.after.log_proba(torch.as_tensor(E[i][1]))) for i in te}

        def meriem_build():
            ix = TransitionIndex(N_CLASSES, k=K)
            for i in te:
                ix.add(i, *LP[i])
            return ix.finalize()

        off["meriem_add"] = med(meriem_build, max(1, args.repeats // 2)) / N
        meriem = meriem_build()
        off["lda_project"] = med(lambda: [(sp.transform(E[i][0], 0), sp.transform(E[i][1], 1)) for i in te], args.repeats) / N
        Z = {i: (sp.transform(E[i][0], 0).cpu(), sp.transform(E[i][1], 1).cpu()) for i in te}

        def member(i):
            z0, z1 = Z[i][0].to(DEVICE), Z[i][1].to(DEVICE)
            return reg.log_member(z0), reg.log_member(z1), 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)

        off["proto_member"] = med(lambda: [member(i) for i in te], args.repeats) / N
        MB = {i: member(i) for i in te}

        lists, entries = {}, {}
        for name, cl in cells.items():
            def file_all(cl=cl):
                hits = {}
                for i in te:
                    z0, z1 = Z[i]
                    l0, l1 = cl.label[cl.assign(z0)], cl.label[cl.assign(z1)]
                    ok = (l0 >= 0) & (l1 >= 0) & (l0 != l1) & ((z1 - z0).norm(dim=1) > TAU)
                    t_ = (l0 * N_CLASSES + l1)[ok]
                    u, n = torch.unique(t_, return_counts=True)
                    for a, b in zip(u.tolist(), n.tolist()):
                        hits.setdefault(a, ([], []))
                        hits[a][0].append(i)
                        hits[a][1].append(b)
                return hits

            off[f"{name}_assign"] = med(file_all, args.repeats) / N
            hits = file_all()
            entries[name] = sum(len(r) for r, _ in hits.values()) / N
            lists[name] = {}
            for key, (r, n) in hits.items():
                o = np.argsort(-np.asarray(n), kind="stable")
                lists[name][key] = (np.asarray(r, np.int32)[o], np.asarray(n, np.int32)[o])

    # ---------------- per query
    qr = {}
    LB = torch.stack([LP[i][0] for i in te])  # [N, P, C]
    LA = torch.stack([LP[i][1] for i in te])
    M0 = torch.stack([MB[i][0] for i in te])
    M1 = torch.stack([MB[i][1] for i in te])
    MV = torch.stack([MB[i][2] for i in te])
    row = {i: j for j, i in enumerate(te)}

    def per_query(fn, reps=args.repeats):
        return float(np.mean([med(lambda a=a, b=b: fn(a, b), reps) for a, b in qc]))

    with torch.no_grad():
        def rank(s):
            return torch.argsort(s, descending=True)

        qr["scan_logistic_warm"] = per_query(lambda a, b: rank((LB[:, :, a] + LA[:, :, b]).topk(K, 1).values.mean(1)))
        qr["scan_proto_warm"] = per_query(lambda a, b: rank((M0[:, :, a] + M1[:, :, b] + BETA * MV).topk(K, 1).values.mean(1)))

        def logistic_cold(a, b):
            s = []
            for i in te:
                e = np.array(store.emb[i])
                s.append((p.before.log_proba(torch.as_tensor(e[0]))[:, a] + p.after.log_proba(torch.as_tensor(e[1]))[:, b]).topk(K).values.mean())
            return rank(torch.stack(s))

        def proto_cold(a, b):
            s = []
            for i in te:
                e = np.array(store.emb[i])
                z0, z1 = sp.transform(e[0], 0), sp.transform(e[1], 1)
                v = reg.log_member(z0)[:, a] + reg.log_member(z1)[:, b] + BETA * 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)
                s.append(v.topk(K).values.mean())
            return rank(torch.stack(s))

        cold_q = qc[:3]  # a cold scan is the per-pair cost times N: 3 queries are enough
        qr["scan_logistic_cold"] = float(np.mean([med(lambda a=a, b=b: logistic_cold(a, b), 1) for a, b in cold_q]))
        qr["scan_proto_cold"] = float(np.mean([med(lambda a=a, b=b: proto_cold(a, b), 1) for a, b in cold_q]))
        qr["meriem_list"] = per_query(lambda a, b: meriem.query(a, b), 200)
        empty = (np.empty(0, np.int32), np.empty(0, np.int32))
        for name in cells:
            qr[f"{name}_list"] = per_query(lambda a, b, L=lists[name]: L.get(a * N_CLASSES + b, empty), 200)
        L = lists["A_1024"]

        def d_warm(a, b):
            r = L.get(a * N_CLASSES + b, empty)[0]
            j = torch.as_tensor([row[int(i)] for i in r], dtype=torch.long)
            s = (LB[j, :, a] + LA[j, :, b]).topk(K, 1).values.mean(1)
            return r[rank(s).cpu().numpy()]

        def d_cold(a, b):
            r = L.get(a * N_CLASSES + b, empty)[0]
            s = []
            for i in r:
                e = np.array(store.emb[int(i)])
                s.append((p.before.log_proba(torch.as_tensor(e[0]))[:, a] + p.after.log_proba(torch.as_tensor(e[1]))[:, b]).topk(K).values.mean())
            return r[rank(torch.stack(s)).cpu().numpy()] if s else r

        qr["D_warm"] = per_query(d_warm)
        qr["D_cold"] = float(np.mean([med(lambda a=a, b=b: d_cold(a, b), 1) for a, b in qc[:10]]))

        # D with the clustering rerank (LDA + class centres + move): memberships in memory / recomputed
        def dp_warm(a, b):
            r = L.get(a * N_CLASSES + b, empty)[0]
            j = torch.as_tensor([row[int(i)] for i in r], dtype=torch.long)
            s = (M0[j, :, a] + M1[j, :, b] + BETA * MV[j]).topk(K, 1).values.mean(1)
            return r[rank(s).cpu().numpy()]

        def dp_cold(a, b):
            r = L.get(a * N_CLASSES + b, empty)[0]
            s = []
            for i in r:
                e = np.array(store.emb[int(i)])
                z0, z1 = sp.transform(e[0], 0), sp.transform(e[1], 1)
                v = reg.log_member(z0)[:, a] + reg.log_member(z1)[:, b] + BETA * 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)
                s.append(v.topk(K).values.mean())
            return r[rank(torch.stack(s)).cpu().numpy()] if s else r

        qr["D_proto_warm"] = per_query(dp_warm)
        qr["D_proto_cold"] = float(np.mean([med(lambda a=a, b=b: dp_cold(a, b), 1) for a, b in qc[:10]]))
        listed = float(np.mean([len(L.get(a * N_CLASSES + b, empty)[0]) / N for a, b in qc]))

    store_b = {
        "embeddings_fp16": 2 * 1024 * 1024 * 2,
        "logistic_logprobs_fp32": 2 * 1024 * N_CLASSES * 4,
        "proto_terms_fp32": (2 * N_CLASSES + 1) * 1024 * 4,
        "meriem_index": meriem.nbytes() / N,
        **{f"{n}_index": 8 * entries[n] for n in cells},  # int32 pair id + int32 count per entry
    }
    res = {"env": env, "settings": {"k": K, "beta": BETA, "tau": TAU, "wd": args.wd},
           "offline_ms_per_pair": off, "query_ms": qr, "D_listed_share": listed, "bytes_per_pair": store_b,
           "entries_per_pair": entries}
    print(json.dumps(res, indent=1), flush=True)
    out = ROOT / "outputs" / f"cluster_index_speed_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps(res, indent=1))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
