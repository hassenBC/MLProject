"""Spatial k-fold cross-validation of the rankers

Usage: uv run python scripts/run_cv.py [--folds 5] [--link-m 5000] [--min-total 3]
"""

from __future__ import annotations

import argparse
import itertools
import json
from datetime import datetime

import numpy as np

from change_retrieval.data import PROCESSED, ROOT, PairIndex, transition_name
from change_retrieval.evaluation import CVResult, fold_metrics, load_coords, paired_bootstrap, query_buckets, spatial_folds, spatial_groups
from change_retrieval.models import ChangeMagnitudeRanker, BackoffProbe, FactorizedFromTo, FactorizedNoCrossTalk, OracleFromTo, PerTransitionProbe, RandomRanker
from change_retrieval.patches import PatchFromTo, PatchMIL, PatchOracle, PatchStore

WD_GRID = [1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4]
PATCH_WD_GRID = [0.1, 1.0, 10.0, 100.0, 1000.0]
PATCH_K_GRID = [4, 8, 16, 32]
MIL_WD_GRID = [0.01, 0.1, 1.0]
_STORE = None


def store():
    global _STORE
    if _STORE is None:
        _STORE = PatchStore()
    return _STORE


def build(name, queries, p):
    """p: selected hyper-parameters, {"wd": ...} (+ "k" for patch methods), or None"""
    wd = None if p is None else p["wd"]
    k = None if p is None else p.get("k")
    return {
        "random": lambda: RandomRanker(queries),
        "change_magnitude": lambda: ChangeMagnitudeRanker(queries),
        "per_transition_probe": lambda: PerTransitionProbe(queries, wd, "chg"),
        "per_transition_probe_mean": lambda: PerTransitionProbe(queries, wd, "mean"),
        "factorized_from_to": lambda: FactorizedFromTo(queries, wd, "split"),
        "factorized_from_to_joint": lambda: FactorizedFromTo(queries, wd, "joint"),
        # ablations
        "factorized_mean_presence": lambda: FactorizedFromTo(queries, wd, "mean"),
        "from_only": lambda: FactorizedFromTo(queries, wd, "split", mode="from_only"),
        "to_only": lambda: FactorizedFromTo(queries, wd, "split", mode="to_only"),
        # oracle (uses test labels)
        "oracle_from_to_ceiling": lambda: OracleFromTo(queries),
        # per-transition baseline with back-off
        "backoff_probe": lambda: BackoffProbe(queries, wd),
        # patch-level models
        "patch_from_to": lambda: PatchFromTo(queries, wd, top_k=k, store=store()),
        "patch_from_to_context": lambda: PatchFromTo(queries, wd, top_k=k, context=True, store=store()),
        # before-head (2015) variants
        "patch_soft": lambda: PatchFromTo(queries, wd, top_k=k, soft=True, store=store()),
        "patch_balanced": lambda: PatchFromTo(queries, wd, top_k=k, balance=0.5, store=store()),
        "patch_shared": lambda: PatchFromTo(queries, wd, top_k=k, shared=True, store=store()),
        "patch_ctx5_before": lambda: PatchFromTo(queries, wd, top_k=k, ctx_before=5, store=store()),
        "patch_gate": lambda: PatchFromTo(queries, wd, top_k=k, gate_beta=(p or {}).get("gate_beta", 0.0), store=store()),
        "patch_smooth": lambda: PatchFromTo(queries, wd, top_k=k, smooth_w=(p or {}).get("smooth_w", 0.0), store=store()),
        "patch_gate_smooth": lambda: PatchFromTo(queries, wd, top_k=k, gate_beta=(p or {}).get("gate_beta", 0.0),
                                                 smooth_w=(p or {}).get("smooth_w", 0.0), store=store()),
        "patch_move": lambda: PatchFromTo(queries, wd, top_k=k, move_beta=(p or {}).get("move_beta", 0.0), store=store()),
        "patch_lambda": lambda: PatchFromTo(queries, wd, top_k=k, lam=1.0 if p is None else p.get("lam", 1.0), store=store()),
        # patch ablations
        "patch_with_change_head": lambda: PatchFromTo(queries, wd, top_k=k, use_change=True, store=store()),
        "patch_untied": lambda: PatchFromTo(queries, wd, top_k=k, tied=False, store=store()),
        # multiple-instance learning
        "patch_mil": lambda: PatchMIL(queries, wd, store=store()),
        # analysis (uses test labels)
        "factorized_no_crosstalk": lambda: FactorizedNoCrossTalk(queries, wd, "split"),
        # patch oracle (uses test labels)
        "patch_oracle_ceiling": lambda: PatchOracle(queries, store=store()),
    }[name]()


TUNED = {"per_transition_probe", "per_transition_probe_mean", "factorized_from_to", "factorized_from_to_joint",
         "factorized_mean_presence", "from_only", "to_only", "backoff_probe", "factorized_no_crosstalk"}
PATCH_TUNED = {"patch_from_to", "patch_from_to_context", "patch_with_change_head", "patch_untied",
               "patch_soft", "patch_balanced", "patch_shared", "patch_ctx5_before", "patch_lambda",
               "patch_gate", "patch_smooth", "patch_gate_smooth", "patch_move"}
LAMBDA_GRID = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
GATE_GRID = [0.0, 0.5, 1.0, 2.0, 4.0]
SMOOTH_GRID = [0.0, 0.5, 1.0]
MOVE_GRID = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0]
POST_GRIDS = {"patch_move": {"move_beta": MOVE_GRID}, "patch_gate": {"gate_beta": GATE_GRID}, "patch_smooth": {"smooth_w": SMOOTH_GRID},
              "patch_gate_smooth": {"gate_beta": GATE_GRID, "smooth_w": SMOOTH_GRID}}
BASELINES = ["per_transition_probe", "factorized_from_to"]


def select_params(name, queries, feats, index, tr, groups, seed):
    """Pick hyper-parameters on an inner spatial split (1 of 4 inner folds) of the training indices"""
    inner_tr, inner_va = spatial_folds(groups[tr], k=4, seed=seed + 100)[0]
    inner_tr, inner_va = tr[inner_tr], tr[inner_va]
    Y = index.relevance(queries, inner_va)
    best = None
    grid = MIL_WD_GRID if name == "patch_mil" else PATCH_WD_GRID if name in PATCH_TUNED else WD_GRID
    k_grid = PATCH_K_GRID if name in PATCH_TUNED else [None]
    for wd in grid:
        m = build(name, queries, {"wd": wd, "k": PATCH_K_GRID[0]}).fit(feats, inner_tr, index)
        grid_post = POST_GRIDS.get(name, {})
        post_cfgs = [dict(zip(grid_post, v)) for v in itertools.product(*grid_post.values())] or [{}]
        for lam in (LAMBDA_GRID if name == "patch_lambda" else [None]):
            if lam is not None:
                m.lam = lam
            for pc in post_cfgs:
                for attr, val in pc.items():
                    setattr(m, attr, val)
                for k in k_grid:
                    if k is not None:
                        m.k = k
                    ap = np.nanmean(fold_metrics(m.score(feats, inner_va), Y)["AP"])
                    if best is None or ap > best[1]:
                        best = ({"wd": wd, "k": k} if k is not None else {"wd": wd}, ap)
                        if lam is not None:
                            best[0]["lam"] = lam
                        best[0].update(pc)
    select_params.last_inner_map = best[1]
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
            p = select_params(name, queries, feats, index, tr, groups, args.seed + f) if name in TUNED | PATCH_TUNED | {"patch_mil"} else None
            chosen_wd[name].append(p)
            S = build(name, queries, p).fit(feats, tr, index).score(feats, te)
            res.per_fold.append(fold_metrics(S, Y[te]))
        results[name] = res
        print(f"  done {name}  params per fold: {chosen_wd[name]}", flush=True)

    cols = ["all", "common", "medium", "rare"]
    print(f"\nmAP (mean ± std over {args.folds} spatial folds)")
    print(f"{'method':<28}" + "".join(f"{c:>16}" for c in cols))
    summaries = {}
    for name, res in results.items():
        s = summaries[name] = res.summary(buckets)
        print(f"{name:<28}" + "".join(f"{s[c]['AP'][0]:>9.3f} ±{s[c]['AP'][1]:.3f}" for c in cols))
    any_res = next(iter(summaries.values()))
    print(f"{'(chance: E[AP] of random)':<28}" + "".join(f"{any_res[c]['chance_AP'][0]:>16.3f}" for c in cols))

    # paired bootstrap against each baseline
    per_query = {n: np.nanmean(np.stack([f["AP"] for f in r.per_fold]), 0) for n, r in results.items()}
    bootstrap = {}
    for base in [b for b in BASELINES if b in per_query]:
        bootstrap[base] = {}
        print(f"\nper-query AP difference vs {base} (mean, 95% bootstrap CI over queries, win rate)")
        for name, ap_q in per_query.items():
            if name == base:
                continue
            bootstrap[base][name] = {b: paired_bootstrap(ap_q[m], per_query[base][m])
                                     for b, m in {"all": np.ones(len(queries), bool), **buckets}.items()}
            d, lo, hi, win = bootstrap[base][name]["all"]
            r = bootstrap[base][name]["rare"]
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
        "chosen_params": chosen_wd,
        "summary": summaries,
        "per_query_AP_mean_over_folds": {n: v.tolist() for n, v in per_query.items()},
        "paired_bootstrap": bootstrap,
    }, indent=1, default=float))
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
