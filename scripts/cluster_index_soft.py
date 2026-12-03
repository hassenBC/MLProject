"""Soft-region cell index: fix the two losses of the hard-cell index (A), using only the regions.

No classifier runs and no pair is scored at query time: everything below happens when a pair is
added, from table lookups in the LDA space, and a query reads one stored, sorted list.

    regions    k-means cells in the LDA space, fitted on training patches of both dates:
               global (K cells over all points) or per class (a few centres inside each class,
               about 512 in total, so every class owns regions). Each region keeps a class
               DISTRIBUTION from the training points that fall in it: log p(class | region).
    weight     of a patch for transition a -> b, from its regions r0 (2015) and r1 (now):
               w = log p(a | r0) + log p(b | r1) + beta * log ||z_now - z_2015||
    filing     each patch that moved more than tau is filed under its F best transitions
               (F = 1: one transition per patch, as in A; F > 1: borderline patches go to several)
    neighbours optional boost gamma * log(1 + n), n = 8-neighbours in the same pair filed under
               the same transition (a real change covers several patches)
    pair score mean of the pair's k best weights in that list; missing slots (fewer than k hits)
               get the index's lowest stored weight. Stored per (pair, transition): one float.

Steps (each tuned on the inner split of every training fold, grid nested):
    S1 soft regions + weights + top-k     F = 1, gamma = 0, global regions
    S2 + multi-filing                     F in {1, 3, 10}
    S3 + per-class regions                regions in {global 512, global 1024, per class}
    S4 + neighbour support                gamma in {0, 0.5, 1, 2}
Reported per step: mAP (all/common/medium/rare), recall, share of pairs read, bytes per pair,
insert ms per pair, paired differences vs the clustering scan, hard-cell A and the baseline.

Usage: uv run python -u scripts/cluster_index_soft.py [--folds-used 5]
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn.functional as F

from change_retrieval.clustering import PatchSample, Space, kmeans, sqdist
from change_retrieval.data import ROOT, PairIndex, transition_name
from change_retrieval.evaluation import CVResult, fold_metrics, load_coords, paired_bootstrap, query_buckets, spatial_folds, spatial_groups
from change_retrieval.index import MISSING
from change_retrieval.patches import COL, DEVICE, N_CLASSES, PatchStore

C = N_CLASSES
REGIONS = ["global512", "global1024", "perclass"]
BETAS = [0.0, 1.0, 2.0, 3.0, 4.0]
TAUS = [0.0, 2.0]
FS = [1, 3, 10]
GAMMAS = [0.0, 0.5, 1.0, 2.0]
KS = [4, 8, 16]
STEPS = {
    "S1_soft_weights_topk": dict(regions=["global512", "global1024"], F=[1], gamma=[0.0]),
    "S2_multi_filing": dict(regions=["global512", "global1024"], F=FS, gamma=[0.0]),
    "S3_per_class_regions": dict(regions=REGIONS, F=FS, gamma=[0.0]),
    "S4_neighbour_support": dict(regions=REGIONS, F=FS, gamma=GAMMAS),
}
ALPHA = 0.1
OFFDIAG = ~torch.eye(C, dtype=torch.bool).reshape(-1)
NB = torch.ones(1, 1, 3, 3)
NB[0, 0, 1, 1] = 0


class SoftRegions:
    def __init__(self, kind, seed=0):
        self.kind, self.seed = kind, seed

    def fit(self, Z, y):
        y = torch.as_tensor(np.asarray(y), dtype=torch.long, device=Z.device)
        if self.kind.startswith("global"):
            self.C, _ = kmeans(Z, int(self.kind[6:]), seed=self.seed)
        else:  # per class: centres proportional to sqrt(n_c), at least 2, about 512 in total
            cls = torch.unique(y).tolist()
            n = torch.tensor([(y == c).sum().item() for c in cls], dtype=torch.float)
            m = torch.clamp((512 * n.sqrt() / n.sqrt().sum()).round(), min=2).long().tolist()
            self.C = torch.cat([kmeans(Z[y == c], min(mc, int((y == c).sum())), seed=self.seed + c)[0] for c, mc in zip(cls, m)])
        a = self.assign(Z)
        cnt = torch.zeros(len(self.C), C, device=Z.device).index_put_((a, y), torch.ones(len(y), device=Z.device), accumulate=True)
        self.logp = torch.log((cnt + ALPHA) / (cnt + ALPHA).sum(1, keepdim=True))  # [R, C]
        self.n_regions = len(self.C)
        return self

    def assign(self, Z, chunk=65536):
        return torch.cat([sqdist(Z[s:s + chunk], self.C).argmin(1) for s in range(0, len(Z), chunk)])


def embed_pairs(store, space, regs, rows):
    """Per pair, once: regions of both dates for every region model, and log move [P].
    -> {kind: {row: (r0, r1)}}, {row: log move}"""
    R, LM = {k: {} for k in regs}, {}
    for i in rows:
        e = np.array(store.emb[int(i)])
        z0, z1 = space.transform(e[0], 0), space.transform(e[1], 1)
        LM[int(i)] = 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)
        for k, reg in regs.items():
            R[k][int(i)] = (reg.assign(z0), reg.assign(z1))
    return R, LM


@torch.no_grad()
def build(reg, R, LM, rows, beta, tau, Fk, gamma, kmax=16):
    """Index for the given pairs -> top-kmax filed weights per (pair, transition) [N, C*C, kmax]
    (-inf where missing) and the number of distinct transitions filed per pair."""
    tops, ntrans = [], []
    off = OFFDIAG.to(DEVICE)
    nb = NB.to(DEVICE)
    for i in rows:
        r0, r1 = R[int(i)]
        lm = LM[int(i)]
        W = (reg.logp[r0][:, :, None] + reg.logp[r1][:, None, :]).reshape(len(r0), C * C) + beta * lm[:, None]
        W = W.masked_fill(~off, -np.inf)
        if tau > 0:
            W[lm <= np.log(tau)] = -np.inf
        top = W.topk(Fk, dim=1)
        filed = torch.zeros_like(W, dtype=torch.bool).scatter_(1, top.indices, torch.isfinite(top.values))
        if gamma > 0:
            n = F.conv2d(filed.T.float().reshape(C * C, 1, 32, 32), nb, padding=1).reshape(C * C, -1).T
            W = W + gamma * torch.log1p(n)
        Wf = W.masked_fill(~filed, -np.inf)
        tops.append(Wf.topk(min(kmax, len(Wf)), dim=0).values.T)  # [C*C, kmax]
        ntrans.append(int(filed.any(0).sum()))
    return torch.stack(tops), np.array(ntrans)


def pair_scores(tops, qcol, k):
    """[N, Q] pooled scores (mean of the k best, missing slots = the index's lowest stored weight)
    and the listed mask."""
    t = tops[:, qcol, :k]
    fin = torch.isfinite(t)
    floor = tops[torch.isfinite(tops)].min() if torch.isfinite(tops).any() else torch.tensor(0.0)
    s = torch.where(fin, t, floor).mean(2)
    listed = fin[:, :, 0]
    return torch.where(listed, s, torch.tensor(MISSING, device=s.device)).cpu().numpy(), listed.cpu().numpy()


def configs(step):
    g = STEPS[step]
    return [dict(regions=r, beta=b, tau=t, F=f, gamma=gm) for r, b, t, f, gm in itertools.product(g["regions"], BETAS, TAUS, g["F"], g["gamma"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds-used", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--region-seed", type=int, default=0, help="k-means seed of the regions only: folds, samples and LDA stay the same")
    ap.add_argument("--smoke", action="store_true", help="1 fold, 30 pairs, small grid: a quick check that it runs")
    args = ap.parse_args()
    if args.smoke:
        global BETAS, TAUS
        args.folds_used, BETAS, TAUS = 1, [2.0], [0.0]
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    qcol = torch.tensor([COL[a] * C + COL[b] for a, b in queries], device=DEVICE)
    Y = index.relevance(queries)
    buckets = query_buckets(Y, queries)
    groups = spatial_groups(load_coords(index.ids), 5000.0)
    folds = spatial_folds(groups, 5, args.seed)
    store = PatchStore()
    sample = PatchSample(store)
    allcfg = configs("S4_neighbour_support")
    res = {s: CVResult(s) for s in STEPS}
    extra = {s: {"chosen": [], "recall": [], "read": [], "bytes_per_pair": [], "insert_ms_per_pair": []} for s in STEPS}
    out = ROOT / "outputs" / f"cluster_index_soft_{datetime.now():%Y%m%d_%H%M%S}_rs{args.region_seed}.json"
    t0 = time.time()

    def fit_regions(pairs, kinds):
        X, y, date, _ = sample.points(np.asarray(pairs), 120_000, args.seed)
        sp = Space("lda", None, "shared", args.seed).fit(X, y, date)
        Z = sp.transform_many(X, date)
        return sp, {k: SoftRegions(k, args.region_seed).fit(Z, y) for k in kinds}

    for f, (tr, te) in enumerate(folds[: args.folds_used]):
        # ---- inner split: score every config once, then pick per step
        itr, iva = spatial_folds(groups[tr], k=4, seed=args.seed + f + 100)[0]
        itr, iva = tr[itr], tr[iva]
        sp, regs = fit_regions(itr, REGIONS)
        if args.smoke:
            iva = iva[:30]
        R, LM = embed_pairs(store, sp, regs, iva)
        Yv = Y[iva]
        inner = {}
        for cfg in allcfg:
            tops, _ = build(regs[cfg["regions"]], R[cfg["regions"]], LM, iva, cfg["beta"], cfg["tau"], cfg["F"], cfg["gamma"])
            for k in KS:
                S, _ = pair_scores(tops, qcol, k)
                inner[(tuple(sorted(cfg.items())), k)] = float(np.nanmean(fold_metrics(S, Yv)["AP"]))
        del R, LM
        print(f"fold {f + 1}: inner grid of {len(inner)} configs done ({time.time() - t0:.0f} s)", flush=True)
        # ---- outer: refit on the whole training fold, evaluate each step's choice
        sp, regs = fit_regions(tr, REGIONS)
        if args.smoke:
            te = te[:30]
        R, LM = embed_pairs(store, sp, regs, te)
        for step in STEPS:
            allowed = {tuple(sorted(c.items())) for c in configs(step)}
            (key, k), val = max(((kk, v) for kk, v in inner.items() if kk[0] in allowed), key=lambda x: x[1])
            cfg = dict(key)
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            tops, ntr = build(regs[cfg["regions"]], R[cfg["regions"]], LM, te, cfg["beta"], cfg["tau"], cfg["F"], cfg["gamma"])
            if DEVICE == "cuda":
                torch.cuda.synchronize()
            ins = 1000 * (time.perf_counter() - t1) / len(te)
            S, listed = pair_scores(tops, qcol, k)
            m = fold_metrics(S, Y[te])
            has = Y[te].any(0)
            m["recall"] = np.where(has, (listed & Y[te]).sum(0) / np.maximum(Y[te].sum(0), 1), np.nan)
            m["read"] = np.where(has, listed.mean(0), np.nan)
            res[step].per_fold.append(m)
            e = extra[step]
            e["chosen"].append({**cfg, "k": k, "inner_mAP": val, "n_regions": regs[cfg["regions"]].n_regions})
            e["bytes_per_pair"].append(float(8 * ntr.mean()))
            e["insert_ms_per_pair"].append(ins)
            print(f"  {step}: mAP {np.nanmean(m['AP']):.3f} recall {np.nanmean(m['recall']):.2f} read {np.nanmean(m['read']):.2f} "
                  f"{8 * ntr.mean():.0f} B/pair insert {ins:.1f} ms (+ projection)  {cfg} k={k}", flush=True)
        del R, LM
        summary = {s: r.summary(buckets) for s, r in res.items()}
        out.write_text(json.dumps({
            "args": vars(args), "steps": STEPS, "betas": BETAS, "taus": TAUS, "ks": KS, "folds_done": f + 1,
            "queries": [[*q, transition_name(q), int(n)] for q, n in zip(queries, Y.sum(0))],
            "buckets": {b: np.flatnonzero(mm).tolist() for b, mm in buckets.items()},
            "heldout_positives": np.stack([Y[t].sum(0) for _, t in folds[: f + 1]]).tolist(),
            "summary": summary, "extra": extra,
            "per_fold_AP": {s: [x["AP"].tolist() for x in r.per_fold] for s, r in res.items()},
        }, indent=1, default=float))
        print(f"  saved {out.relative_to(ROOT)} ({time.time() - t0:.0f} s)", flush=True)

    # ---- paired comparisons (needs all 5 folds, same as the earlier runs)
    if args.folds_used == 5:
        ref = {
            "clustering scan (LDA + centres)": json.loads((ROOT / "outputs/cluster_cv_shared_20261130_140418.json").read_text())["per_fold_AP"]["cluster_lda_proto"],
            "baseline (logistic)": json.loads((ROOT / "outputs/cluster_cv_shared_20261130_140415.json").read_text())["per_fold_AP"]["patch_from_to"],
            "hard-cell A (512, tau 4)": json.loads((ROOT / "outputs/cluster_index_20261201_132018.json").read_text())["per_fold_AP"]["A_512_tau4"],
        }
        cmp = {}
        for s, r in res.items():
            a = np.nanmean(np.stack([x["AP"] for x in r.per_fold]), 0)
            cmp[s] = {}
            for n, v in ref.items():
                b = np.nanmean(np.array(v, float), 0)
                cmp[s][n] = {bk: dict(zip(["diff", "lo", "hi", "win"], paired_bootstrap(a[mk], b[mk])))
                             for bk, mk in {"all": np.ones(len(a), bool), **{k_: np.isin(np.arange(len(a)), v_) for k_, v_ in json.loads(out.read_text())["buckets"].items()}}.items()}
                d = cmp[s][n]["all"]
                print(f"{s} - {n}: {d['diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]", flush=True)
        dd = json.loads(out.read_text())
        dd["paired"] = cmp
        out.write_text(json.dumps(dd, indent=1, default=float))
    print(f"\n{'step':<24}{'mAP':>7}{'common':>8}{'medium':>8}{'rare':>7}{'recall':>8}{'read':>7}{'B/pair':>8}{'ins ms':>8}")
    for s, sm in summary.items():
        e = extra[s]
        print(f"{s:<24}{sm['all']['AP'][0]:>7.3f}{sm['common']['AP'][0]:>8.3f}{sm['medium']['AP'][0]:>8.3f}{sm['rare']['AP'][0]:>7.3f}"
              f"{sm['all']['recall'][0]:>8.2f}{sm['all']['read'][0]:>7.2f}{np.mean(e['bytes_per_pair']):>8.0f}{np.mean(e['insert_ms_per_pair']):>8.1f}")


if __name__ == "__main__":
    main()
