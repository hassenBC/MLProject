"""Spatial cross-validation of the clustering rankers (one shared space, class regions).

Same protocol as run_cv.py: queries = transitions with >= 3 positive pairs, 5 spatial folds,
mAP per frequency bucket. Per outer fold, the pooling size top_k and the move weight beta are
picked on an inner spatial split of the training fold (1 of 4 inner folds); both only change
scoring, so the inner model is fitted once and the grid is scanned from cached memberships.

With --baseline, the logistic patch from/to model (run_cv.py "patch_from_to") runs in the same
folds, for paired per-query comparisons, in three variants that share the same fits:
    patch_from_to           log P_before(a) + log P_after(b)            (weight decay, top_k tuned)
    patch_from_to_move_lda  ... + beta * log ||z_recent - z_2015||, z in the LDA space
    patch_from_to_move_raw  ... + beta * log ||z_recent - z_2015||, z in the raw standardised space
The move term is the same as in the clustering rankers (Space fitted on the training pairs only);
weight decay, top_k and beta are picked jointly on the same inner split, beta without refit.
So both families get the move term and the same top_k / beta grids.

Every result file stores per-fold, per-query AP; scripts/cluster_compare.py does the paired
comparisons between any two methods (also across files run with the same folds).

Usage: uv run python scripts/run_clustering.py [--methods cluster_lda_proto ...] [--baseline]
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

import numpy as np

import torch

from change_retrieval.clustering import METHODS, ClusterFromTo, PatchSample, Space
from change_retrieval.data import ROOT, PairIndex, transition_name
from change_retrieval.evaluation import CVResult, fold_metrics, load_coords, paired_bootstrap, query_buckets, spatial_folds, spatial_groups
from change_retrieval.patches import PatchStore

K_GRID = [4, 8, 16, 32]
# one grid for every model (clustering and logistic + move). The first runs used [0 .. 2], then
# [0 .. 6] after the inner split kept picking the top value; widened again so no model is capped.
BETA_GRID = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0]


def tune(model, queries, index, tr, groups, seed):
    """Fit once on the inner training split, pick (top_k, beta) by inner-validation mAP."""
    inner_tr, inner_va = spatial_folds(groups[tr], k=4, seed=seed + 100)[0]
    inner_tr, inner_va = tr[inner_tr], tr[inner_va]
    model.fit(None, inner_tr, index)
    Y = index.relevance(queries, inner_va)
    best = None
    for beta in BETA_GRID:
        model.beta = beta
        for k in K_GRID:
            model.k = k
            ap = np.nanmean(fold_metrics(model.score(None, inner_va), Y)["AP"])
            if best is None or ap > best[1]:
                best = ({"k": k, "beta": beta}, ap)
    return best


class LogisticWithMove:
    """run_cv "patch_from_to" (two logistic heads, fitted once) + the move term of the clustering
    rankers, beta * log ||z_recent - z_2015||, measured in a Space fitted on the same pairs.
    Patch log-probabilities and moves are cached per pair, so top_k / beta / space are scanned
    without refitting."""

    def __init__(self, run_cv, queries, wd, store, sample, seed=0, spaces=("lda", "raw"), max_points=120_000):
        self.run_cv, self.queries, self.wd, self.store, self.sample = run_cv, queries, wd, store, sample
        self.seed, self.space_kinds, self.max_points = seed, spaces, max_points
        self.fit_seconds = 0.0

    def fit(self, idx, index):
        t = time.time()
        self.m = self.run_cv.build("patch_from_to", self.queries, {"wd": self.wd, "k": K_GRID[0]}).fit(None, idx, index)
        self.fit_seconds = time.time() - t  # logistic heads only (what plain patch_from_to costs)
        X, y, date, _ = self.sample.points(np.asarray(idx), self.max_points, self.seed)
        self.spaces = {s: Space(s, None, "shared", self.seed).fit(X, y, date) for s in self.space_kinds}
        self._cache = {}
        return self

    @torch.no_grad()
    def terms(self, i):
        if i not in self._cache:
            lb, la = self.m.patch_logprobs(i)
            e = self.store.pair(i)
            moves = {}
            for name, sp in self.spaces.items():
                z0, z1 = sp.transform(e[0], 0), sp.transform(e[1], 1)
                moves[name] = (0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)).cpu()
            self._cache[i] = (lb.cpu(), la.cpu(), moves)
        return self._cache[i]

    def score(self, idx, k, beta=0.0, space=None):
        a, b = self.m.a.cpu(), self.m.b.cpu()
        out = []
        for i in idx:
            lb, la, moves = self.terms(int(i))
            s = lb[:, a] + la[:, b]
            if beta:
                s = s + beta * moves[space][:, None]
            out.append(s.topk(k, dim=0).values.mean(0).numpy())
        return np.stack(out)


BASELINE_VARIANTS = {"patch_from_to": None, "patch_from_to_move_lda": "lda", "patch_from_to_move_raw": "raw"}


def run_baseline(queries, index, folds, groups, Y, store, sample, seed, log, results, chosen, timing, save):
    """The three logistic variants per fold; (wd, k, beta) tuned on the inner split.
    Results go into results/chosen (possibly holding folds from a resumed run) and are saved after
    every fold; folds already present are skipped."""
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import run_cv

    run_cv._STORE = store
    res = {v: results.setdefault(v, CVResult(v)) for v in BASELINE_VARIANTS}
    for v in BASELINE_VARIANTS:
        chosen.setdefault(v, [])
    for key in ("logistic_fits", "logistic_fit_seconds", "wall_seconds"):
        timing.setdefault(key, 0)
    t0 = time.time() - timing["wall_seconds"]
    for f, (tr, te) in enumerate(folds):
        if all(len(res[v].per_fold) > f for v in BASELINE_VARIANTS):
            log(f"  baseline fold {f + 1}: resumed")
            continue
        inner_tr, inner_va = spatial_folds(groups[tr], k=4, seed=seed + f + 100)[0]
        inner_tr, inner_va = tr[inner_tr], tr[inner_va]
        Yv = index.relevance(queries, inner_va)
        best = {v: None for v in BASELINE_VARIANTS}
        for wd in run_cv.PATCH_WD_GRID:
            m = LogisticWithMove(run_cv, queries, wd, store, sample, seed).fit(inner_tr, index)
            timing["logistic_fits"] += 1
            timing["logistic_fit_seconds"] += m.fit_seconds
            for v, space in BASELINE_VARIANTS.items():
                for beta in ([0.0] if space is None else BETA_GRID):
                    for k in K_GRID:
                        ap = np.nanmean(fold_metrics(m.score(inner_va, k, beta, space), Yv)["AP"])
                        if best[v] is None or ap > best[v][1]:
                            best[v] = ({"wd": wd, "k": k, "beta": beta}, ap)
            del m
        fitted = {}
        for v, space in BASELINE_VARIANTS.items():
            p, inner = best[v]
            if p["wd"] not in fitted:
                fitted[p["wd"]] = LogisticWithMove(run_cv, queries, p["wd"], store, sample, seed).fit(tr, index)
                timing["logistic_fits"] += 1
                timing["logistic_fit_seconds"] += fitted[p["wd"]].fit_seconds
            S = fitted[p["wd"]].score(te, p["k"], p["beta"], space)
            res[v].per_fold.append(fold_metrics(S, Y[te]))
            chosen[v].append({**p, "inner_mAP": inner})
            log(f"  {v} fold {f + 1}: mAP {np.nanmean(res[v].per_fold[-1]['AP']):.3f}  {p}  ({time.time() - t0:.0f} s)")
        del fitted
        timing["wall_seconds"] = time.time() - t0
        save()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--link-m", type=float, default=5000.0)
    ap.add_argument("--min-total", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--align", default="shared", choices=["shared", "per_date"])
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--baseline", action="store_true", help="also run the logistic patch_from_to model")
    ap.add_argument("--resume", help="earlier result file of this script: its finished folds/methods are kept")
    args = ap.parse_args()

    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= args.min_total]
    Y = index.relevance(queries)
    buckets = query_buckets(Y, queries)
    groups = spatial_groups(load_coords(index.ids), args.link_m)
    folds = spatial_folds(groups, args.folds, args.seed)
    store = PatchStore()
    t = time.time()
    sample = PatchSample(store)
    print(f"{len(queries)} queries; {len(sample.rows)} sampled training patches ({time.time() - t:.0f} s)", flush=True)

    out = ROOT / "outputs" / f"cluster_cv_{args.align}_{datetime.now():%Y%m%d_%H%M%S}.json"
    results, chosen, timing = {}, {}, {}
    if args.resume:  # keep finished folds (baseline) and finished methods, write to a new file
        old = json.loads((ROOT / args.resume).read_text())
        for n, folds_m in old["per_fold_metrics"].items():
            results[n] = CVResult(n, [{k: np.array(v, dtype=float) for k, v in fm.items()} for fm in folds_m])
        chosen, timing = old["chosen_params"], old["timing"]
        print(f"resumed from {args.resume}: " + ", ".join(f"{n} ({len(r.per_fold)} folds)" for n, r in results.items()), flush=True)

    def log(msg):
        print(msg, flush=True)

    def save():
        """Written after every method, so a crash late in a long run keeps what is done."""
        cols = ["all", "common", "medium", "rare"]
        done = {n: r for n, r in results.items() if r.per_fold}
        summaries = {n: r.summary(buckets) for n, r in done.items()}
        per_query = {n: np.nanmean(np.stack([f["AP"] for f in r.per_fold]), 0) for n, r in done.items()}
        n_pos = np.stack([Y[te].sum(0) for _, te in folds])  # held-out positives per (fold, query)
        out.write_text(json.dumps({
            "args": vars(args),
            "beta_grid": BETA_GRID, "k_grid": K_GRID,
            "queries": [[*q, transition_name(q), int(n)] for q, n in zip(queries, Y.sum(0))],
            "buckets": {b: np.flatnonzero(m).tolist() for b, m in buckets.items()},
            "heldout_positives": n_pos.tolist(),
            "chosen_params": chosen,
            "timing": timing,
            "summary": summaries,
            "per_fold_AP": {n: [f["AP"].tolist() for f in r.per_fold] for n, r in results.items()},
            "per_fold_metrics": {n: [{k: v.tolist() for k, v in f.items()} for f in r.per_fold] for n, r in results.items()},
            "per_query_AP_mean_over_folds": {n: v.tolist() for n, v in per_query.items()},
        }, indent=1, default=float))
        log(f"  saved {out.relative_to(ROOT)}")
        return summaries, cols

    if args.baseline:  # first: the long one
        run_baseline(queries, index, folds, groups, Y, store, sample, args.seed, log,
                     results, chosen, timing.setdefault("baseline", {}), save)

    for name in args.methods:
        if name in results and len(results[name].per_fold) == len(folds):
            log(f"  {name}: resumed")
            continue
        res, chosen[name] = CVResult(name), []
        t = time.time()
        fit_s = 0.0
        for f, (tr, te) in enumerate(folds):
            m = ClusterFromTo(queries, name, align=args.align, store=store, sample=sample, seed=args.seed)
            t1 = time.time()
            p, inner = tune(m, queries, index, tr, groups, args.seed + f)
            m.k, m.beta = p["k"], p["beta"]
            t2 = time.time()
            m.fit(None, tr, index)
            fit_s += time.time() - t2
            S = m.score(None, te)
            res.per_fold.append(fold_metrics(S, Y[te]))
            chosen[name].append({**p, "inner_mAP": inner, "T": m.regions.T, "tune_seconds": t2 - t1})
            log(f"  {name} fold {f + 1}: mAP {np.nanmean(res.per_fold[-1]['AP']):.3f}  {p}  ({time.time() - t:.0f} s)")
        timing[name] = {"fits": 2 * len(folds), "final_fit_seconds": fit_s, "wall_seconds": time.time() - t}
        results[name] = res
        save()

    summaries, cols = save()
    log(f"\nmAP (mean ± std over {args.folds} spatial folds), align={args.align}")
    log(f"{'method':<26}" + "".join(f"{c:>16}" for c in cols))
    for name, s in summaries.items():
        log(f"{name:<26}" + "".join(f"{s[c]['AP'][0]:>9.3f} ±{s[c]['AP'][1]:.3f}" for c in cols))
    log("paired comparisons: uv run python scripts/cluster_compare.py " + str(out.relative_to(ROOT)))


if __name__ == "__main__":
    main()
