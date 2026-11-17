"""Spatial k-fold cross-validation of the rankers.

Weight decay is selected per method and per outer fold on an inner spatial split of the
training fold (never on the held-out fold).

Usage: uv run python scripts/run_cv.py [--folds 5] [--link-m 5000] [--min-total 3]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np

from change_retrieval.data import PROCESSED, ROOT, PairIndex, transition_name
from change_retrieval.evaluation import CVResult, fold_metrics, load_coords, paired_bootstrap, query_buckets, spatial_folds, spatial_groups
from change_retrieval.models import ChangeMagnitudeRanker, BackoffProbe, FactorizedFromTo, OracleFromTo, PerTransitionProbe, RandomRanker

WD_GRID = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]


def build(name, queries, wd):
    return {
        "random": lambda: RandomRanker(queries),
        "change_magnitude": lambda: ChangeMagnitudeRanker(queries),
        "per_transition_probe": lambda: PerTransitionProbe(queries, wd, "chg"),
        "per_transition_probe_mean": lambda: PerTransitionProbe(queries, wd, "mean"),
        "factorized_from_to": lambda: FactorizedFromTo(queries, wd, "split"),
        "factorized_from_to_joint": lambda: FactorizedFromTo(queries, wd, "joint"),
        # ablations: presence only (global means, no change localisation), one-sided heads
        "factorized_mean_presence": lambda: FactorizedFromTo(queries, wd, "mean"),
        "from_only": lambda: FactorizedFromTo(queries, wd, "split", mode="from_only"),
        "to_only": lambda: FactorizedFromTo(queries, wd, "split", mode="to_only"),
        # ceiling of the factorized scoring rule (ground-truth heads; uses test labels)
        "oracle_from_to_ceiling": lambda: OracleFromTo(queries),
        # stronger per-transition baseline: own classifier per transition, backing off to from/to
        "backoff_probe": lambda: BackoffProbe(queries, wd),
    }[name]()


TUNED = {"per_transition_probe", "per_transition_probe_mean", "factorized_from_to", "factorized_from_to_joint",
         "factorized_mean_presence", "from_only", "to_only", "backoff_probe"}
BASELINE = "per_transition_probe"


def select_wd(name, queries, feats, index, tr, groups, seed):
    """Pick weight decay on an inner spatial split (1 of 4 inner folds) of the training indices."""
    inner_tr, inner_va = spatial_folds(groups[tr], k=4, seed=seed + 100)[0]
    inner_tr, inner_va = tr[inner_tr], tr[inner_va]
    Y = index.relevance(queries, inner_va)
    best = None
    for wd in WD_GRID:
        S = build(name, queries, wd).fit(feats, inner_tr, index).score(feats, inner_va)
        m = np.nanmean(fold_metrics(S, Y)["AP"])
        if best is None or m > best[1]:
            best = (wd, m)
    return best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--link-m", type=float, default=5000.0)
    ap.add_argument("--min-total", type=int, default=3, help="min positives in the dataset for a transition to be a query")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--methods", nargs="+", default=[
        "random", "change_magnitude", "per_transition_probe", "per_transition_probe_mean",
        "factorized_from_to", "factorized_from_to_joint", "factorized_mean_presence", "from_only", "to_only",
        "backoff_probe", "oracle_from_to_ceiling"])
    args = ap.parse_args()

    index = PairIndex.load()
    feats = dict(np.load(PROCESSED / "features.npz"))
    assert list(feats["ids"]) == index.ids, "features.npz is stale: rerun scripts/cache_features.py"

    all_q = index.all_transitions()
    Yall = index.relevance(all_q)
    queries = [q for q, n in zip(all_q, Yall.sum(0)) if n >= args.min_total]
    Y = index.relevance(queries)
    buckets = query_buckets(Y, queries)
    groups = spatial_groups(load_coords(index.ids), args.link_m)
    folds = spatial_folds(groups, args.folds, args.seed)
    print(f"{len(queries)} queries ({', '.join(f'{b}: {m.sum()}' for b, m in buckets.items())}); "
          f"{groups.max()} spatial groups (link {args.link_m:.0f} m); fold sizes {[len(te) for _, te in folds]}")

    results, chosen_wd = {}, {}
    for name in args.methods:
        res, chosen_wd[name] = CVResult(name), []
        for f, (tr, te) in enumerate(folds):
            wd = select_wd(name, queries, feats, index, tr, groups, args.seed + f) if name in TUNED else None
            chosen_wd[name].append(wd)
            S = build(name, queries, wd).fit(feats, tr, index).score(feats, te)
            res.per_fold.append(fold_metrics(S, Y[te]))
        results[name] = res
        print(f"  done {name}  wd per fold: {chosen_wd[name]}", flush=True)

    cols = ["all", "common", "medium", "rare"]
    print(f"\nmAP (mean ± std over {args.folds} spatial folds)")
    print(f"{'method':<28}" + "".join(f"{c:>16}" for c in cols))
    summaries = {}
    for name, res in results.items():
        s = summaries[name] = res.summary(buckets)
        print(f"{name:<28}" + "".join(f"{s[c]['AP'][0]:>9.3f} ±{s[c]['AP'][1]:.3f}" for c in cols))
    any_res = next(iter(summaries.values()))
    print(f"{'(chance: E[AP] of random)':<28}" + "".join(f"{any_res[c]['chance_AP'][0]:>16.3f}" for c in cols))

    # paired per-query comparison against the per-transition probe (bootstrap over queries)
    per_query = {n: np.nanmean(np.stack([f["AP"] for f in r.per_fold]), 0) for n, r in results.items()}
    bootstrap = {}
    if BASELINE in per_query:
        print(f"\nper-query AP difference vs {BASELINE} (mean, 95% bootstrap CI over queries, win rate)")
        for name, ap_q in per_query.items():
            if name == BASELINE:
                continue
            bootstrap[name] = {}
            for b, m in {"all": np.ones(len(queries), bool), **buckets}.items():
                bootstrap[name][b] = paired_bootstrap(ap_q[m], per_query[BASELINE][m])
            d, lo, hi, win = bootstrap[name]["all"]
            r = bootstrap[name]["rare"]
            print(f"{name:<28} all {d:+.3f} [{lo:+.3f}, {hi:+.3f}] wins {win:.0%}   rare {r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]")

    n_pos = np.stack([(Y[te].sum(0)) for _, te in folds])
    scored = n_pos[n_pos > 0]
    print(f"\nheld-out positives per scored (query, fold): median {np.median(scored):.0f}, "
          f"exactly 1 in {(scored == 1).mean():.0%}; rare bucket exactly 1 in {(n_pos[:, buckets['rare']][n_pos[:, buckets['rare']] > 0] == 1).mean():.0%}")

    print("\nP@10 / R@10 (all queries)")
    for name, s in summaries.items():
        print(f"{name:<28} {s['all']['P@10'][0]:.3f} / {s['all']['R@10'][0]:.3f}")

    out = ROOT / "outputs" / f"cv_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({
        "args": vars(args),
        "queries": [[*q, transition_name(q), int(n)] for q, n in zip(queries, Y.sum(0))],
        "chosen_weight_decay": chosen_wd,
        "summary": summaries,
        "per_query_AP_mean_over_folds": {n: v.tolist() for n, v in per_query.items()},
        "paired_bootstrap_vs_probe": bootstrap,
    }, indent=1, default=float))
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
