"""Index retrieval without scoring pairs: hard cells in the LDA space, queries read lists.

Each held-out patch is projected once (LDA, fitted on the training fold) and given a hard cell per
date. A patch that changed cell label and moved more than tau goes into the inverted list of its
(label_2015, label_recent). A query a -> b reads that list; a pair's score is the number of its
patches in it. No pair is scored against classes or transitions, and unlisted pairs are never visited.

    A  per-date cells   k-means (K cells) on training points of both dates; cell label = majority class
    B  joint cells      k-means on [z_2015, z_recent] of training patches; label = majority transition
    C  LSH buckets      `bits` random hyperplanes through the training mean; label = majority class
    D  A + rerank       pairs listed by A, ranked by a scan model (LDA-proto, optionally logistic +
                        raw move); unlisted pairs are not scored

Every (variant, K or bits, tau) is reported as a curve point (none is picked on the test folds):
mAP (unlisted pairs tied last, as for the scan), mAP_listed (unlisted relevant pairs = never
retrieved), list recall, share of pairs visited per query, cell purity on training points, and the
assignment cost per pair. The scan references (LDA-proto and logistic + raw move) reuse, per fold,
the (k, beta, wd) chosen on the inner split by the earlier run_clustering.py runs.

Usage: uv run python -u scripts/cluster_index.py [--logistic] [--folds-used 5]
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
from change_retrieval.clustering import ClusterFromTo, PatchSample, Space, kmeans, sqdist  # noqa: E402
from change_retrieval.data import ROOT, PairIndex, transition_name  # noqa: E402
from change_retrieval.evaluation import CVResult, fold_metrics, load_coords, query_buckets, spatial_folds, spatial_groups  # noqa: E402
from change_retrieval.index import MISSING  # noqa: E402
from change_retrieval.metrics import average_precision_listed  # noqa: E402
from change_retrieval.patches import COL, DEVICE, N_CLASSES, PatchStore  # noqa: E402

A_CELLS = [64, 128, 256, 512, 1024]
B_CELLS = [128, 256, 512, 1024]
C_BITS = [6, 8, 10, 12]
TAUS = [0.0, 1.0, 2.0, 3.0, 4.0]
PROTO_RUN = "outputs/cluster_cv_shared_20261130_140418.json"  # chosen (k, beta) of cluster_lda_proto
BASE_RUN = "outputs/cluster_cv_shared_20261130_140415.json"  # chosen (wd, k, beta) of logistic + raw move


def majority(cell: torch.Tensor, y: torch.Tensor, n_cells: int, n_labels: int):
    """Majority label per cell (-1 if empty) and purity (share of points whose cell label is theirs)."""
    y = torch.as_tensor(np.asarray(y), dtype=torch.long)
    counts = torch.zeros(n_cells, n_labels).index_put_((cell, y), torch.ones(len(y)), accumulate=True)
    lab = torch.where(counts.sum(1) > 0, counts.argmax(1), torch.tensor(-1))
    return lab, float((lab[cell] == y).float().mean())


class Cells:
    """Nearest-centroid cells (A, B) or LSH buckets (C) with a label per cell."""

    def __init__(self, kind, size, seed=0):
        self.kind, self.size, self.seed = kind, size, seed

    def fit(self, Z, y, n_labels):
        if self.kind == "lsh":
            g = torch.Generator().manual_seed(self.seed)
            self.mu = Z.mean(0)
            self.H = torch.randn(Z.shape[1], self.size, generator=g)
            self.pow = 2 ** torch.arange(self.size)
            n = 2 ** self.size
        else:
            self.C, _ = kmeans(Z, self.size, seed=self.seed)
            n = len(self.C)
        self.label, self.purity = majority(self.assign(Z), y, n, n_labels)
        self.n_cells, self.n_used = n, int((self.label >= 0).sum())
        return self

    def assign(self, Z, chunk=65536):
        if self.kind == "lsh":
            return torch.cat([(((Z[s:s + chunk] - self.mu) @ self.H > 0).long() * self.pow).sum(1) for s in range(0, len(Z), chunk)])
        return torch.cat([sqdist(Z[s:s + chunk], self.C).argmin(1) for s in range(0, len(Z), chunk)])


def counts_per_pair(lab0, lab1, move, tau, joint=False):
    """[n_pairs, C*C] patch hits per transition list. lab*: [n_pairs, P] labels (-1 = unlabelled).
    Per-date cells: a patch hits (l0, l1) if l0 != l1 and it moved > tau. Joint cells: lab0 holds
    the transition label, it hits if that transition is a change and it moved > tau."""
    n, c = lab0.shape[0], N_CLASSES
    if joint:
        t = lab0
        ok = (t >= 0) & (t // c != t % c) & (move > tau)
    else:
        t = lab0 * c + lab1
        ok = (lab0 >= 0) & (lab1 >= 0) & (lab0 != lab1) & (move > tau)
    flat = (torch.arange(n)[:, None] * c * c + t)[ok]
    return torch.bincount(flat, minlength=n * c * c).reshape(n, c * c).numpy()


def evaluate(S, listed, Yte):
    """fold_metrics on S (unlisted = MISSING, tied last) + listed AP, recall, share visited."""
    S = np.where(listed, S, MISSING)
    m = fold_metrics(S, Yte)
    nq = Yte.shape[1]
    has = Yte.any(0)
    m["AP_listed"] = np.array([average_precision_listed(S[:, q], Yte[:, q], listed[:, q]) if has[q] else np.nan for q in range(nq)])
    m["recall"] = np.array([(listed[:, q] & Yte[:, q]).sum() / Yte[:, q].sum() if has[q] else np.nan for q in range(nq)])
    m["visited"] = np.where(has, listed.mean(0), np.nan)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--folds-used", type=int, default=5)
    ap.add_argument("--link-m", type=float, default=5000.0)
    ap.add_argument("--min-total", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--logistic", action="store_true", help="also rerank with logistic + raw move (5 logistic fits)")
    args = ap.parse_args()

    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= args.min_total]
    qcol = np.array([COL[a] * N_CLASSES + COL[b] for a, b in queries])
    Y = index.relevance(queries)
    buckets = query_buckets(Y, queries)
    groups = spatial_groups(load_coords(index.ids), args.link_m)
    folds = spatial_folds(groups, args.folds, args.seed)
    store = PatchStore()
    sample = PatchSample(store)
    proto_p = json.loads((ROOT / PROTO_RUN).read_text())["chosen_params"]["cluster_lda_proto"]
    base_p = json.loads((ROOT / BASE_RUN).read_text())["chosen_params"]["patch_from_to_move_raw"]
    if args.logistic:
        import run_cv
        from run_clustering import LogisticWithMove

        run_cv._STORE = store

    results, info = {}, {}
    out = ROOT / "outputs" / f"cluster_index_{datetime.now():%Y%m%d_%H%M%S}.json"

    def add(name, f, m, extra=None):
        results.setdefault(name, CVResult(name)).per_fold.append(m)
        if extra:
            for k, v in extra.items():
                info.setdefault(name, {}).setdefault(k, []).append(v)

    t_start = time.time()
    for f, (tr, te) in enumerate(folds[: args.folds_used]):
        t0 = time.time()
        Yte = Y[te]
        X, y, date, _ = sample.points(np.asarray(tr), 120_000, args.seed)
        space = Space("lda", None, "shared", args.seed).fit(X, y, date)
        Ztr = space.transform_many(X, date).cpu()
        del X
        # paired training patches (both dates) for the joint cells
        j = np.flatnonzero(np.isin(sample.rows, tr))
        j = np.random.default_rng(args.seed).permutation(j)[:60_000]
        J = torch.cat([space.transform_many(sample.emb[0, j], np.zeros(len(j), int)),
                       space.transform_many(sample.emb[1, j], np.ones(len(j), int))], 1).cpu()
        yJ = sample.before[j].astype(np.int64) * N_CLASSES + sample.after[j].astype(np.int64)

        cells = {("A", K): Cells("kmeans", K, args.seed).fit(Ztr, y, N_CLASSES) for K in A_CELLS}
        cells |= {("C", b): Cells("lsh", b, args.seed).fit(Ztr, y, N_CLASSES) for b in C_BITS}
        cells |= {("B", K): Cells("kmeans", K, args.seed).fit(J, yJ, N_CLASSES ** 2) for K in B_CELLS}

        # held-out pairs: project once, assign once per date (timed per cell model)
        lab = {key: ([], []) for key in cells}
        moves, cost = [], {key: 0.0 for key in cells}
        t_proj = 0.0
        for i in te:
            e = np.asarray(store.emb[int(i)])
            t1 = time.perf_counter()
            z0, z1 = space.transform(e[0], 0).cpu(), space.transform(e[1], 1).cpu()
            t_proj += time.perf_counter() - t1
            moves.append((z1 - z0).norm(dim=1))
            for key, c in cells.items():
                t1 = time.perf_counter()
                if key[0] == "B":
                    lab[key][0].append(c.label[c.assign(torch.cat([z0, z1], 1))])
                    lab[key][1].append(None)
                else:
                    lab[key][0].append(c.label[c.assign(z0)])
                    lab[key][1].append(c.label[c.assign(z1)])
                cost[key] += time.perf_counter() - t1
        move = torch.stack(moves)
        n_te = len(te)
        print(f"fold {f + 1}: {n_te} held-out pairs, fit + assign {time.time() - t0:.0f} s", flush=True)

        # scan references, with the parameters chosen earlier on this fold's inner split
        pp = proto_p[f]
        proto = ClusterFromTo(queries, "cluster_lda_proto", top_k=pp["k"], beta=pp["beta"], store=store, sample=sample, seed=args.seed)
        proto.fit(None, tr, index)
        S_proto = proto.score(None, te)
        add("scan_lda_proto", f, evaluate(S_proto, np.ones_like(Yte, bool), Yte))
        S_log = None
        if args.logistic:
            bp = base_p[f]
            lm = LogisticWithMove(run_cv, queries, bp["wd"], store, sample, args.seed, spaces=("raw",)).fit(tr, index)
            S_log = lm.score(te, bp["k"], bp["beta"], "raw")
            add("scan_logistic_move_raw", f, evaluate(S_log, np.ones_like(Yte, bool), Yte))
            del lm

        for key, c in cells.items():
            kind, size = key
            L0 = torch.stack(lab[key][0])
            L1 = None if kind == "B" else torch.stack(lab[key][1])
            for tau in TAUS:
                H = counts_per_pair(L0, L1, move, tau, joint=kind == "B")[:, qcol].astype(float)
                listed = H > 0
                name = f"{kind}_{size}_tau{tau:g}"
                add(name, f, evaluate(H, listed, Yte),
                    {"purity": c.purity, "cells_used": c.n_used, "assign_ms_per_pair": 1000 * cost[key] / n_te,
                     "entries_per_pair": float(listed.sum() / n_te)})
                if kind == "A":
                    add(f"D_proto_{size}_tau{tau:g}", f, evaluate(S_proto, listed, Yte))
                    if S_log is not None:
                        add(f"D_logistic_{size}_tau{tau:g}", f, evaluate(S_log, listed, Yte))
        info.setdefault("_fold", {}).setdefault("project_ms_per_pair", []).append(1000 * t_proj / n_te)
        print(f"  done in {time.time() - t0:.0f} s; scan_lda_proto {np.nanmean(results['scan_lda_proto'].per_fold[-1]['AP']):.3f}"
              + (f", scan_logistic_move_raw {np.nanmean(results['scan_logistic_move_raw'].per_fold[-1]['AP']):.3f}" if S_log is not None else ""),
              flush=True)

        # save after every fold
        summary = {n: r.summary(buckets) for n, r in results.items()}
        out.write_text(json.dumps({
            "args": vars(args), "a_cells": A_CELLS, "b_cells": B_CELLS, "c_bits": C_BITS, "taus": TAUS,
            "scan_params_from": [PROTO_RUN, BASE_RUN], "folds_done": f + 1,
            "queries": [[*q, transition_name(q), int(n)] for q, n in zip(queries, Y.sum(0))],
            "buckets": {b: np.flatnonzero(m).tolist() for b, m in buckets.items()},
            "heldout_positives": np.stack([Y[t].sum(0) for _, t in folds[: f + 1]]).tolist(),
            "summary": summary, "info": info,
            "per_fold_AP": {n: [x["AP"].tolist() for x in r.per_fold] for n, r in results.items()},
            "per_fold_metrics": {n: [{k: v.tolist() for k, v in x.items()} for x in r.per_fold] for n, r in results.items()},
            "wall_seconds": time.time() - t_start,
        }, indent=1, default=float))
        print(f"  saved {out.relative_to(ROOT)}", flush=True)

    # short table: best tau per (variant, size) is NOT selected; print all, sorted by mAP
    print(f"\n{'variant':<22}{'mAP':>7}{'listed':>8}{'common':>8}{'medium':>8}{'rare':>7}{'recall':>8}{'visited':>9}")
    for n in sorted(summary, key=lambda n: -summary[n]["all"]["AP"][0]):
        s = summary[n]
        print(f"{n:<22}{s['all']['AP'][0]:>7.3f}{s['all']['AP_listed'][0]:>8.3f}{s['common']['AP'][0]:>8.3f}"
              f"{s['medium']['AP'][0]:>8.3f}{s['rare']['AP'][0]:>7.3f}{s['all']['recall'][0]:>8.3f}{s['all']['visited'][0]:>9.3f}")


if __name__ == "__main__":
    main()
