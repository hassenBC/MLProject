"""Spatial CV of the inverted transition index built on the patch before/after heads.

Per outer fold: hyper-parameters (wd, k) of the patch method are selected on the inner split of
the training fold exactly as in run_cv.py; the heads are fitted on the training fold; the
held-out pairs are inserted into one index per variant (top_m, diag_competes); each query reads
its list. All variants are reported as a curve: no operating point is chosen on test folds.

Per variant: mAP (absent pairs tied last, as for the scan), mAP_listed (absent pairs = not
retrieved), list recall (fraction of relevant pairs listed), index entries / bytes per pair,
insertion time per pair (heads excluded, reported separately), query time. The scan is timed on
the same cached log-probs (score every pair for the query, then sort).

Usage: uv run python -u scripts/run_index.py [--only-folds 0] [--method patch_from_to] [--tag x]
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
from run_cv import build, select_params, store  # noqa: E402

from change_retrieval.data import PROCESSED, ROOT, PairIndex, transition_name  # noqa: E402
from change_retrieval.evaluation import CVResult, fold_metrics, load_coords, query_buckets, spatial_folds, spatial_groups  # noqa: E402
from change_retrieval.index import MISSING, TransitionIndex  # noqa: E402
from change_retrieval.metrics import average_precision_listed  # noqa: E402
from change_retrieval.patches import COL, DEVICE, N_CLASSES  # noqa: E402

VARIANTS = [(None, False)] + [(m, d) for d in (False, True) for m in (1, 2, 3, 5, 10)]


def vname(m, d):
    return "exact" if m is None else f"top{m}{'_diag' if d else ''}"


def timed(fn, reps):
    fn()  # warm-up
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) * 1000 / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-folds", type=int, nargs="*", default=None)
    ap.add_argument("--method", default="patch_from_to", choices=["patch_from_to", "patch_from_to_context", "patch_soft", "patch_balanced", "patch_shared", "patch_ctx5_before", "patch_lambda"])
    ap.add_argument("--link-m", type=float, default=5000.0)
    ap.add_argument("--min-total", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    torch.set_num_threads(16)

    index = PairIndex.load()
    feats = dict(np.load(PROCESSED / "features.npz"))
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= args.min_total]
    qcols = [(COL[a], COL[b]) for a, b in queries]
    Y = index.relevance(queries)
    buckets = query_buckets(Y, queries)
    groups = spatial_groups(load_coords(index.ids), args.link_m)
    folds = spatial_folds(groups, args.folds, args.seed)
    run_folds = list(args.only_folds) if args.only_folds is not None else list(range(args.folds))
    context = args.method == "patch_from_to_context"
    st = store()

    names = ["scan"] + [vname(*v) for v in VARIANTS]
    res = {n: CVResult(n) for n in names}
    listed_ap = {n: [] for n in names}  # per fold: per-query AP with absent = not retrieved
    recall = {n: [] for n in names}  # per fold: per-query fraction of relevant pairs listed
    stats = {n: {"entries_per_pair": [], "bytes_per_pair": [], "insert_ms_per_pair": [], "query_ms": [], "empty_lists_of_342": []} for n in names}
    chosen, exact_diff, heads_ms = [], [], []
    for f in run_folds:
        tr, te = folds[f]
        t0 = time.time()
        p = select_params(args.method, queries, feats, index, tr, groups, args.seed + f)
        model = build(args.method, queries, p).fit(feats, tr, index)
        chosen.append(p)
        print(f"fold {f}: params {p}, select+fit {(time.time() - t0) / 60:.1f} min", flush=True)

        # the one pass of the heads per pair (shared by every variant)
        t0 = time.perf_counter()
        logp = []
        with torch.no_grad():
            for i in te:
                lb, la = model.patch_logprobs(int(i))
                logp.append((lb.cpu(), la.cpu()))
        heads_ms.append((time.perf_counter() - t0) * 1000 / len(te))
        LB, LA = torch.stack([x[0] for x in logp]), torch.stack([x[1] for x in logp])  # [N, P, C]
        Yte, rows = Y[te], np.asarray(te)

        # scan: score every pair for the query, then sort
        S_scan = model.score(feats, te)
        res["scan"].per_fold.append(fold_metrics(S_scan, Yte))
        listed_ap["scan"].append(np.array([average_precision_listed(S_scan[:, q], Yte[:, q], np.ones(len(te), bool)) for q in range(len(queries))]))
        recall["scan"].append(np.where(Yte.any(0), 1.0, np.nan))
        k = p["k"]

        def scan_query(a=qcols[0][0], b=qcols[0][1]):
            s = (LB[:, :, a] + LA[:, :, b]).topk(k, dim=1).values.mean(1)
            return torch.argsort(s, descending=True)[:10]

        stats["scan"]["query_ms"].append(np.mean([timed(lambda a=a, b=b: scan_query(a, b), 5) for a, b in qcols[:20]]))
        stats["scan"]["entries_per_pair"].append(0)
        stats["scan"]["bytes_per_pair"].append(LB[0].numel() * 2 * 4)  # float32 log-probs of both heads
        stats["scan"]["insert_ms_per_pair"].append(0.0)
        stats["scan"]["empty_lists_of_342"].append(0)

        for m, d in VARIANTS:
            n = vname(m, d)
            idx = TransitionIndex(N_CLASSES, k=k, top_m=m, diag_competes=d)
            t0 = time.perf_counter()
            for i, (lb, la) in zip(rows, logp):
                idx.add(int(i), lb, la)
            idx.finalize()
            insert_ms = (time.perf_counter() - t0) * 1000 / len(te)
            S = idx.score_matrix(rows, qcols)
            listed = S > MISSING
            res[n].per_fold.append(fold_metrics(S, Yte))
            listed_ap[n].append(np.array([average_precision_listed(S[:, q], Yte[:, q], listed[:, q]) for q in range(len(queries))]))
            recall[n].append(np.array([(listed[:, q] & Yte[:, q]).sum() / Yte[:, q].sum() if Yte[:, q].any() else np.nan for q in range(len(queries))]))
            s = stats[n]
            s["entries_per_pair"].append(idx.n_entries() / len(te))
            s["bytes_per_pair"].append(idx.nbytes() / len(te))
            s["insert_ms_per_pair"].append(insert_ms)
            s["query_ms"].append(np.mean([timed(lambda a=a, b=b: idx.query(a, b, top=10), 200) for a, b in qcols]))
            s["empty_lists_of_342"].append(N_CLASSES * (N_CLASSES - 1) - len(idx.lists))
            if m is None:
                exact_diff.append(float(np.abs(S - S_scan).max()))
            print(f"  {n:<10} mAP {np.nanmean(res[n].per_fold[-1]['AP']):.3f}  listed {np.nanmean(listed_ap[n][-1]):.3f}  "
                  f"recall {np.nanmean(recall[n][-1]):.3f}  {s['entries_per_pair'][-1]:.0f} entries/pair  "
                  f"insert {insert_ms:.1f} ms/pair  query {s['query_ms'][-1] * 1000:.1f} us", flush=True)
        print(f"  scan      mAP {np.nanmean(res['scan'].per_fold[-1]['AP']):.3f}  query {stats['scan']['query_ms'][-1] * 1000:.1f} us; "
              f"heads {heads_ms[-1]:.1f} ms/pair; exact vs scan max|diff| {exact_diff[-1]:.1e}", flush=True)

    masks = {"all": np.any(np.stack(list(buckets.values())), 0), **buckets}

    def bucket_mean(per_fold):  # mean over folds of per-fold nanmean over the bucket's queries
        return {b: float(np.nanmean([np.nanmean(v[mk]) for v in per_fold])) for b, mk in masks.items()}

    summary = {n: {"AP_ties_last": {b: v["AP"][0] for b, v in res[n].summary(buckets).items()},
                   "AP_listed": bucket_mean(listed_ap[n]), "list_recall": bucket_mean(recall[n]),
                   **{key: float(np.mean(v)) for key, v in stats[n].items()}} for n in names}
    print(f"\nfolds {run_folds} | heads {np.mean(heads_ms):.1f} ms/pair")
    print(f"{'variant':<11}{'mAP':>7}{'listed':>8}{'rare':>7}{'recall':>8}{'entries':>9}{'B/pair':>8}{'ins ms':>8}{'q us':>8}{'empty':>7}")
    for n, s in summary.items():
        print(f"{n:<11}{s['AP_ties_last']['all']:>7.3f}{s['AP_listed']['all']:>8.3f}{s['AP_listed']['rare']:>7.3f}"
              f"{s['list_recall']['all']:>8.3f}{s['entries_per_pair']:>9.0f}{s['bytes_per_pair']:>8.0f}"
              f"{s['insert_ms_per_pair']:>8.1f}{s['query_ms'] * 1000:>8.1f}{s['empty_lists_of_342']:>7.0f}")
    out = ROOT / "outputs" / f"index_{datetime.now():%Y%m%d_%H%M%S}{'_' + args.tag if args.tag else ''}.json"
    out.write_text(json.dumps({
        "args": vars(args), "folds_run": run_folds, "chosen_params": chosen, "heads_ms_per_pair": heads_ms,
        "queries": [[*q, transition_name(q)] for q in queries], "summary": summary,
        "exact_vs_scan_max_abs_diff": exact_diff,
    }, indent=1, default=float))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
