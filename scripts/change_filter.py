"""Drop unchanged-looking patches before scoring: accuracy and speed.

When a pair is added, each patch gets a free, label-free change signal: 1 - cos between its 2015
and recent DINO embeddings (L2-normalised, nothing fitted). Patches below a threshold are dropped;
only the kept ones are scored. The threshold keeps a share `keep` of the truly changed patches of
the TRAINING pairs (sampled patches of the training fold), so no test label sets it.

Pair score with a filter: mean of the top min(k, n_kept) kept patch scores; a pair with no kept
patch is not listed (tied last). keep = 1.0 means no filter (the plain scan).

Models, refitted per fold with the (wd, k, beta) their inner split chose in the earlier runs:
    logistic            two logistic heads, no move term (= Meriem's exact index, which reproduces it)
    logistic_move_raw   + beta * log ||z_recent - z_2015|| in the raw standardised space
    lda_proto           LDA + prototypes with its move term

--speed (fold 1 only): per pair, the cost of adding it (read, 1 - cos, model on the kept patches)
and of one query over the 200 held-out pairs when only kept patches are stored and read.

Usage: uv run python -u scripts/change_filter.py [--speed]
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
from change_retrieval.clustering import ClusterFromTo, PatchSample  # noqa: E402
from change_retrieval.data import ROOT, PairIndex, transition_name  # noqa: E402
from change_retrieval.evaluation import CVResult, fold_metrics, load_coords, query_buckets, spatial_folds, spatial_groups  # noqa: E402
from change_retrieval.index import MISSING  # noqa: E402
from change_retrieval.patches import DEVICE, PatchFromTo, PatchStore  # noqa: E402

KEEPS = [1.0, 0.99, 0.95, 0.90, 0.80]
PROTO_RUN = "outputs/cluster_cv_shared_20261130_140418.json"
BASE_RUN = "outputs/cluster_cv_shared_20261130_140415.json"


def one_minus_cos(e):
    """e: [2, P, D] -> [P] 1 - cos(z_2015, z_recent)."""
    e = torch.as_tensor(e).float()
    e = e / e.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return 1 - (e[0] * e[1]).sum(-1)


def thresholds(sample, tr):
    """1 - cos threshold per keep level: keeps that share of the training fold's changed patches."""
    j = np.flatnonzero(np.isin(sample.rows, tr) & sample.changed)
    d = torch.cat([one_minus_cos(sample.emb[:, j[s:s + 50000]]) for s in range(0, len(j), 50000)]).numpy()
    return {kp: (-np.inf if kp >= 1 else float(np.quantile(d, 1 - kp))) for kp in KEEPS}


def pool(S, keep, k):
    """S [P, Q] patch scores, keep [P] bool -> [Q] pair scores (mean of top min(k, n_kept) kept)."""
    n = int(keep.sum())
    if n == 0:
        return torch.full((S.shape[1],), MISSING)
    return S[keep].topk(min(k, n), dim=0).values.mean(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds-used", type=int, default=5)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()
    import run_cv
    from run_clustering import LogisticWithMove

    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    Y = index.relevance(queries)
    buckets = query_buckets(Y, queries)
    folds = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)
    store = PatchStore()
    run_cv._STORE = store
    sample = PatchSample(store)
    pp = json.loads((ROOT / PROTO_RUN).read_text())["chosen_params"]["cluster_lda_proto"]
    bp = json.loads((ROOT / BASE_RUN).read_text())["chosen_params"]
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"

    if args.speed:
        return speed(args, queries, folds, store, sample, pp, bp, stamp)

    names = [f"{m}_keep{kp:g}" for m in ("logistic", "logistic_move_raw", "lda_proto") for kp in KEEPS]
    res = {n: CVResult(n) for n in names}
    extra = {"kept_share": {kp: [] for kp in KEEPS}, "changed_kept": {kp: [] for kp in KEEPS}, "thresholds": []}
    out = ROOT / "outputs" / f"change_filter_{stamp}.json"
    t0 = time.time()
    for f, (tr, te) in enumerate(folds[: args.folds_used]):
        thr = thresholds(sample, tr)
        extra["thresholds"].append(thr)
        p_lo, p_mv, p_pr = bp["patch_from_to"][f], bp["patch_from_to_move_raw"][f], pp[f]
        logi = {}
        for wd in {p_lo["wd"], p_mv["wd"]}:
            logi[wd] = LogisticWithMove(run_cv, queries, wd, store, sample, 0, spaces=("raw",)).fit(tr, index)
        proto = ClusterFromTo(queries, "cluster_lda_proto", top_k=p_pr["k"], beta=p_pr["beta"], store=store, sample=sample).fit(None, tr, index)
        S = {n: [] for n in names}
        kept, chk = {kp: [] for kp in KEEPS}, {kp: [] for kp in KEEPS}
        for i in te:
            i = int(i)
            d = one_minus_cos(np.array(store.emb[i]))
            ch = torch.as_tensor(store.changed[i])
            lb, la, mv = logi[p_lo["wd"]].terms(i)
            s_lo = lb[:, logi[p_lo["wd"]].m.a.cpu()] + la[:, logi[p_lo["wd"]].m.b.cpu()]
            lb2, la2, mv2 = logi[p_mv["wd"]].terms(i)
            s_mv = lb2[:, logi[p_mv["wd"]].m.a.cpu()] + la2[:, logi[p_mv["wd"]].m.b.cpu()] + p_mv["beta"] * mv2["raw"][:, None]
            s_pr = proto.patch_scores(i)
            for kp in KEEPS:
                keep = d > thr[kp]
                kept[kp].append(float(keep.float().mean()))
                if ch.any():
                    chk[kp].append(float(keep[ch].float().mean()))
                S[f"logistic_keep{kp:g}"].append(pool(s_lo, keep, p_lo["k"]))
                S[f"logistic_move_raw_keep{kp:g}"].append(pool(s_mv, keep, p_mv["k"]))
                S[f"lda_proto_keep{kp:g}"].append(pool(s_pr, keep, p_pr["k"]))
        for n in names:
            res[n].per_fold.append(fold_metrics(torch.stack(S[n]).numpy(), Y[te]))
        for kp in KEEPS:
            extra["kept_share"][kp].append(float(np.mean(kept[kp])))
            extra["changed_kept"][kp].append(float(np.mean(chk[kp])))
        del logi, proto
        print(f"fold {f + 1} ({time.time() - t0:.0f} s): " + "  ".join(
            f"{m} " + "/".join(f"{np.nanmean(res[f'{m}_keep{kp:g}'].per_fold[-1]['AP']):.3f}" for kp in KEEPS)
            for m in ("logistic", "logistic_move_raw", "lda_proto")) +
            "  | kept " + "/".join(f"{extra['kept_share'][kp][-1]:.2f}" for kp in KEEPS), flush=True)
        out.write_text(json.dumps({
            "args": vars(args), "keeps": KEEPS, "folds_done": f + 1, "params_from": [PROTO_RUN, BASE_RUN],
            "queries": [[*q, transition_name(q), int(n)] for q, n in zip(queries, Y.sum(0))],
            "buckets": {b: np.flatnonzero(m).tolist() for b, m in buckets.items()},
            "heldout_positives": np.stack([Y[t].sum(0) for _, t in folds[: f + 1]]).tolist(),
            "summary": {n: r.summary(buckets) for n, r in res.items()},
            "extra": {k: ({str(a): b for a, b in v.items()} if isinstance(v, dict) else [{str(a): b for a, b in x.items()} for x in v]) for k, v in extra.items()},
            "per_fold_AP": {n: [x["AP"].tolist() for x in r.per_fold] for n, r in res.items()},
        }, indent=1, default=float))
        print(f"  saved {out.relative_to(ROOT)}", flush=True)


def speed(args, queries, folds, store, sample, pp, bp, stamp):
    """Fold 1: cost of adding a pair and of one query, when only kept patches are stored."""
    tr, te = folds[0]
    te = [int(i) for i in te]
    N = len(te)
    thr = thresholds(sample, tr)
    p = PatchFromTo(queries, bp["patch_from_to"][0]["wd"], top_k=8, store=store).fit(None, tr, index_load())
    proto = ClusterFromTo(queries, "cluster_lda_proto", top_k=8, beta=2.0, store=store, sample=sample).fit(None, tr, index_load())
    sp, reg = proto.space, proto.regions
    a, b = int(p.a[0]), int(p.b[0])

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def med(fn):
        fn()
        sync()
        ts = []
        for _ in range(args.repeats):
            t = time.perf_counter()
            fn()
            sync()
            ts.append(time.perf_counter() - t)
        return 1000 * float(np.median(ts))

    out = {"env": {"device": DEVICE, "torch_threads": torch.get_num_threads(), "n_pairs": N, "repeats": args.repeats}, "by_keep": {}}
    D = {i: one_minus_cos(np.array(store.emb[i])) for i in te}
    for kp in KEEPS:
        K = {i: torch.nonzero(D[i] > thr[kp]).flatten().numpy() for i in te}
        # compacted store: only kept patches, as one contiguous array per pair (what a deployment would keep)
        C = {i: np.ascontiguousarray(np.array(store.emb[i])[:, K[i]]) for i in te}
        r = {"kept_share": float(np.mean([len(K[i]) / 1024 for i in te]))}
        with torch.no_grad():
            r["add_read_ms"] = med(lambda: [np.array(store.emb[i]) for i in te]) / N
            r["add_cos_ms"] = med(lambda: [one_minus_cos(np.array(store.emb[i])) for i in te]) / N - r["add_read_ms"]
            r["add_heads_ms"] = med(lambda: [(p.before.log_proba(torch.as_tensor(C[i][0])), p.after.log_proba(torch.as_tensor(C[i][1]))) for i in te]) / N
            r["add_lda_ms"] = med(lambda: [(reg.log_member(sp.transform(C[i][0], 0)), reg.log_member(sp.transform(C[i][1], 1))) for i in te if C[i].shape[1]]) / N

            def q_logistic():
                s = []
                for i in te:
                    e = C[i]
                    if e.shape[1] == 0:
                        continue
                    v = p.before.log_proba(torch.as_tensor(e[0]))[:, a] + p.after.log_proba(torch.as_tensor(e[1]))[:, b]
                    s.append(v.topk(min(8, len(v))).values.mean())
                return torch.argsort(torch.stack(s), descending=True)

            def q_proto():
                s = []
                for i in te:
                    e = C[i]
                    if e.shape[1] == 0:
                        continue
                    z0, z1 = sp.transform(e[0], 0), sp.transform(e[1], 1)
                    v = reg.log_member(z0)[:, a] + reg.log_member(z1)[:, b] + 2.0 * 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)
                    s.append(v.topk(min(8, len(v))).values.mean())
                return torch.argsort(torch.stack(s), descending=True)

            r["query_logistic_cold_ms"] = med(q_logistic)
            r["query_proto_cold_ms"] = med(q_proto)
        r["bytes_per_pair"] = r["kept_share"] * 2 * 1024 * 1024 * 2 + 1024 // 8
        out["by_keep"][str(kp)] = r
        print(f"keep {kp}: " + ", ".join(f"{k} {v:.3g}" for k, v in r.items()), flush=True)
    f = ROOT / "outputs" / f"change_filter_speed_{stamp}.json"
    f.write_text(json.dumps(out, indent=1))
    print(f"saved {f.relative_to(ROOT)}")


def index_load():
    return PairIndex.load()


if __name__ == "__main__":
    main()
