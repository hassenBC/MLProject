"""Does clustering reduce how many pairs a user inspects before finding the 2nd correct pair?

Metric (per held-out fold, per query with >= 2 positives in that fold): the rank of the 2nd
relevant pair, i.e. pairs inspected to find two. Reported as mean, median, geometric mean and
the share found within 10. Every variant starts from the out-of-fold patch log-probabilities
(scripts/dump_patch_probs.py), so nothing is refitted.

Hyper-parameters are chosen per held-out fold on the OTHER folds' instances (lowest mean
log-rank), so a fold's own labels never pick its settings.

Families:
  topk        baseline pooling: mean of the top-k patch scores
  smooth      blend each patch's class probabilities with its 3x3/5x5 neighbourhood (spatial
              region smoothing), then same-patch scoring and top-k
  joint       smooth the same-patch score map exp(s) itself (local mass of the transition)
  component   threshold exp(s), 8-connected regions, pair score = mass of the strongest region
  propagate   pair-level kNN graph (within the fold): add alpha x neighbours' scores
  mmr         pair-level diversification of the top of the ranking
  feedback    interactive: after each inspected pair, re-rank the rest by similarity to the
              confirmed hits / rejected pairs (different protocol, reported separately)
"""

from __future__ import annotations

import itertools
import os
import json
import sys
import time

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn.functional as F

from change_retrieval.data import PROCESSED, PairIndex
from qualitative import OUT

DEV = "cuda" if torch.cuda.is_available() else "cpu"
G = 32
K_GRID = [1, 2, 4, 8, 16, 32, 64]


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- data
SRC = sys.argv[1] if len(sys.argv) > 1 else "oof_patch_logp.npz"  # alternative heads: pooling only
QUICK = SRC != "oof_patch_logp.npz"
d = np.load(OUT / SRC)
FOLD = d["fold"]
NF = FOLD.max() + 1
QUERIES = [tuple(int(x) for x in q) for q in d["queries"]]
CID = {int(c): i for i, c in enumerate(d["class_ids"])}
A = torch.tensor([CID[a] for a, _ in QUERIES], device=DEV)
B = torch.tensor([CID[b] for _, b in QUERIES], device=DEV)
LB = torch.tensor(d["lb"], device=DEV)  # [N, 1024, C] fp16
LA = torch.tensor(d["la"], device=DEV)
N, NQ = LB.shape[0], len(QUERIES)
INDEX = PairIndex.load()
Y = INDEX.relevance(QUERIES)
log(f"{N} pairs, {NQ} queries, {NF} folds")


def patch_scores(qs, lb=LB, la=LA):
    """[N, 1024, len(qs)] float32 same-patch log-scores."""
    return lb[:, :, A[qs]].float() + la[:, :, B[qs]].float()


def per_query_chunks(fn, chunk=16):
    """Apply fn(patch_scores [N,1024,q]) -> [N,q] over query chunks."""
    out = []
    for s in range(0, NQ, chunk):
        qs = torch.arange(s, min(s + chunk, NQ), device=DEV)
        out.append(fn(patch_scores(qs), qs))
    return torch.cat(out, 1).cpu().numpy()


# ---------------------------------------------------------------- metric
def rank2(S):
    """[N, Q] scores -> list of (fold, query, rank of 2nd positive) for instances with >= 2 positives."""
    rng = np.random.default_rng(0)
    res = np.full((NF, NQ), np.nan)
    for f in range(NF):
        idx = FOLD == f
        s = S[idx] + rng.random(S[idx].shape) * 1e-9  # random tie-breaking
        order = np.argsort(-s, 0)
        y = np.take_along_axis(Y[idx], order, 0)
        c = np.cumsum(y, 0)
        ok = c[-1] >= 2
        res[f, ok] = np.argmax(c[:, ok] >= 2, 0) + 1
    return res  # NaN where < 2 positives


def summary(R):
    r = R[~np.isnan(R)]
    return {"mean": r.mean(), "median": np.median(r), "geo": np.exp(np.log(r).mean()),
            "within10": (r <= 10).mean(), "n": len(r)}


def random_expectation():
    R = np.full((NF, NQ), np.nan)
    for f in range(NF):
        n, m = (FOLD == f).sum(), Y[FOLD == f].sum(0)
        R[f, m >= 2] = 2 * (n + 1) / (m[m >= 2] + 1)
    return R


def nested(variants: dict):
    """variants: {param: R [NF, NQ]} -> R assembled with per-fold choice on the other folds."""
    out, picks = np.full((NF, NQ), np.nan), []
    for f in range(NF):
        other = [p for p in range(NF) if p != f]
        best = min(variants, key=lambda k: np.nanmean(np.log(variants[k][other])))
        out[f] = variants[best][f]
        picks.append(best)
    return out, picks


# ---------------------------------------------------------------- pooling families
def topk_scores(k):
    return per_query_chunks(lambda s, qs: s.topk(k, 1).values.mean(1))


def all_topk(fn_scores):
    """fn_scores(s, qs) -> modified patch scores [N,1024,q]; returns {k: S}."""
    outs = {k: [] for k in K_GRID}
    for s0 in range(0, NQ, 16):
        qs = torch.arange(s0, min(s0 + 16, NQ), device=DEV)
        s = fn_scores(patch_scores(qs), qs)
        top = s.topk(max(K_GRID), 1).values
        for k in K_GRID:
            outs[k].append(top[:, :k].mean(1).cpu())
    return {k: torch.cat(v, 1).numpy() for k, v in outs.items()}


def box(x, size):
    """x [N, 1024, C] -> local mean over size x size neighbourhood (same shape)."""
    n, _, c = x.shape
    t = x.permute(0, 2, 1).reshape(n, c, G, G)
    t = F.avg_pool2d(t, size, stride=1, padding=size // 2, count_include_pad=False)
    return t.reshape(n, c, G * G).permute(0, 2, 1)


def smoothed_logp(lp, w, size):
    p = lp.float().exp()
    out = []
    for s in range(0, N, 100):  # chunk over pairs for memory
        ps = p[s:s + 100]
        out.append(((1 - w) * ps + w * box(ps, size)).clamp_min(1e-8).log().half())
    return torch.cat(out)


def component_scores(t):
    """Pair score = probability mass of the strongest 8-connected region with exp(s) >= t."""
    struct = np.zeros((3, 3, 3), bool)
    struct[1] = True  # connect within a map only
    S = np.zeros((N, NQ))
    for s0 in range(0, NQ, 8):
        qs = torch.arange(s0, min(s0 + 8, NQ), device=DEV)
        p = patch_scores(qs).exp()  # [N, 1024, q]
        mx = p.max(1).values.cpu().numpy()
        p = p.permute(0, 2, 1).reshape(-1, G, G).cpu().numpy()  # [N*q, 32, 32]
        lab, nl = ndi.label(p >= t, structure=struct)
        mass = np.bincount(lab.ravel(), weights=p.ravel(), minlength=nl + 1)
        owner = np.zeros(nl + 1, int)
        owner[lab.ravel()] = np.repeat(np.arange(len(p)), G * G)
        best = np.zeros(len(p))
        np.maximum.at(best, owner[1:], mass[1:])
        best = best.reshape(N, len(qs))
        S[:, s0:s0 + len(qs)] = np.where(best > 0, best, mx * 1e-3)  # no region: rank by max patch, below all
    return S


# ---------------------------------------------------------------- pair-level families
def descriptors():
    """Query-independent pair descriptors, L2-normalised."""
    f = dict(np.load(PROCESSED / "features.npz"))
    out = {}
    for name, x in {"chg": np.concatenate([f["chg1"], f["chg2"]], 1),
                    "mean": np.concatenate([f["mean1"], f["mean2"]], 1)}.items():
        x = x - x.mean(0)
        out[name] = x / np.linalg.norm(x, axis=1, keepdims=True)
    # predicted transition histogram: average over patches of P_before (x) P_after, Hellinger
    h = torch.zeros(N, LB.shape[2], LB.shape[2], device=DEV)
    for s in range(0, N, 50):
        pb, pa = LB[s:s + 50].float().exp(), LA[s:s + 50].float().exp()
        h[s:s + 50] = torch.einsum("npi,npj->nij", pb, pa) / pb.shape[1]
    h = h.reshape(N, -1).sqrt().cpu().numpy()
    h = h - h.mean(0)
    out["hist"] = h / np.linalg.norm(h, axis=1, keepdims=True)
    return out


def zfold(S):
    """Per fold and query: -log(rank). Rank-based, so the long junk tail cannot squash the top
    (z-scores of log-scores did: their std is set by the tail)."""
    Z = np.zeros_like(S)
    for f in range(NF):
        i = FOLD == f
        Z[i] = -np.log(np.argsort(np.argsort(-S[i], 0), 0) + 1.0)
    return Z


def propagate(S, D, kk, alpha):
    Z, out = zfold(S), np.zeros_like(S)
    for f in range(NF):
        i = np.flatnonzero(FOLD == f)
        sim = D[i] @ D[i].T
        np.fill_diagonal(sim, -np.inf)
        nb = np.argsort(-sim, 1)[:, :kk]
        out[i] = Z[i] + alpha * Z[i][nb].mean(1)
    return out


def mmr(S, D, lam, top=60):
    """Greedy diversification of the top of each fold's ranking; returns scores reproducing that order."""
    Z, out = zfold(S), np.zeros_like(S)
    for f in range(NF):
        i = np.flatnonzero(FOLD == f)
        sim = D[i] @ D[i].T
        for q in range(NQ):
            z = Z[i, q]
            cand = list(np.argsort(-z)[:top])
            chosen = []
            while cand:
                if chosen:
                    pen = sim[np.ix_(cand, chosen)].max(1)
                    j = int(np.argmax(z[cand] - lam * pen))
                else:
                    j = 0
                chosen.append(cand.pop(j))
            sc = z.copy() - 1e3  # rest keep their order below the diversified head
            sc[chosen] = np.arange(len(chosen), 0, -1).astype(float)
            out[i, q] = sc
    return out


def feedback(S, D, beta, gamma):
    """Simulated user: inspect best remaining pair, label it, re-rank by
    z + beta * mean sim(confirmed hits) - gamma * mean sim(rejected). Returns R [NF, NQ]."""
    Z, R = zfold(S), np.full((NF, NQ), np.nan)
    for f in range(NF):
        i = np.flatnonzero(FOLD == f)
        y = Y[i]
        sim = D[i] @ D[i].T if D.ndim == 2 else None
        for q in np.flatnonzero(y.sum(0) >= 2):
            if D.ndim == 3:
                sim = D[i, q] @ D[i, q].T
            z = Z[i, q].copy()
            left = np.ones(len(i), bool)
            pos_sum, neg_sum, npos, nneg, hits, step = np.zeros(len(i)), np.zeros(len(i)), 0, 0, 0, 0
            while hits < 2:
                cur = z + (beta * pos_sum / max(npos, 1)) - (gamma * neg_sum / max(nneg, 1))
                cur[~left] = -np.inf
                j = int(np.argmax(cur))
                left[j], step = False, step + 1
                if y[j, q]:
                    hits, npos, pos_sum = hits + 1, npos + 1, pos_sum + sim[j]
                else:
                    nneg, neg_sum = nneg + 1, neg_sum + sim[j]
            R[f, q] = step
    return R


def query_descriptors(top=8, dim=256):
    """Per (pair, query): exp(s)-weighted mean DINO embedding of the pair's top patches for that
    query, both dates, random-projected to `dim`, centred per query and L2-normalised.
    'Does this pair show the transition the way the confirmed hit does?'"""
    path = OUT / f"qdesc_top{top}_d{dim}.npy"
    if path.exists():
        return np.load(path)
    from change_retrieval.patches import PatchStore
    store = PatchStore()
    g = torch.Generator(device=DEV).manual_seed(0)
    P = torch.randn(2048, dim, device=DEV, generator=g) / dim ** 0.5
    out = np.zeros((N, NQ, dim), np.float32)
    for i in range(N):
        e = torch.as_tensor(np.asarray(store.pair(i)), device=DEV).float()  # [2, 1024, 1024]
        s = LB[i, :, A].float() + LA[i, :, B].float()  # [1024, Q]
        v, ix = s.topk(top, 0)  # [top, Q]
        w = torch.softmax(v, 0)
        f = torch.cat([torch.einsum("tq,tqd->qd", w, e[0][ix]), torch.einsum("tq,tqd->qd", w, e[1][ix])], 1)
        out[i] = (f @ P).cpu().numpy()
        if i % 200 == 0:
            log(f"  qdesc {i}/{N}")
    out -= out.mean(0, keepdims=True)
    out /= np.linalg.norm(out, axis=2, keepdims=True) + 1e-9
    np.save(path, out)
    return out


def hit_similarity_auc(S, Dq, lo=5, hi=40):
    """Diagnostic: after the top-ranked hit, among pairs ranked lo..hi, how well does cosine to
    that hit separate positives from negatives (AUC), versus the score itself?"""
    from sklearn.metrics import roc_auc_score
    a_sim, a_sc = [], []
    for f in range(NF):
        i = np.flatnonzero(FOLD == f)
        for q in np.flatnonzero(Y[i].sum(0) >= 2):
            order = np.argsort(-S[i, q])
            y = Y[i[order], q]
            h = order[np.argmax(y)]
            band = order[lo:hi]
            yb = Y[i[band], q]
            if yb.all() or not yb.any():
                continue
            a_sim.append(roc_auc_score(yb, Dq[i[band], q] @ Dq[i[h], q]))
            a_sc.append(roc_auc_score(yb, S[i[band], q]))
    return float(np.mean(a_sim)), float(np.mean(a_sc)), len(a_sim)


def paired(Ra, Rb, n_boot=5000, seed=0):
    """Mean log-rank difference (b - a; < 0 means b needs fewer pairs), bootstrap over queries."""
    m = ~np.isnan(Ra) & ~np.isnan(Rb)
    dq = [np.log(Rb[:, q][m[:, q]]) - np.log(Ra[:, q][m[:, q]]) for q in range(NQ) if m[:, q].any()]
    rng = np.random.default_rng(seed)
    boots = [np.concatenate([dq[j] for j in rng.integers(len(dq), size=len(dq))]).mean() for _ in range(n_boot)]
    return float(np.concatenate(dq).mean()), *np.percentile(boots, [2.5, 97.5])


# ---------------------------------------------------------------- run
def main():
    t0 = time.time()
    rows = {}

    allR = {}

    def report(name, R, picks=None):
        allR[name] = R
        s = summary(R)
        rows[name] = {**{k: float(v) for k, v in s.items()}, "picks": [str(p) for p in picks] if picks else None}
        log(f"{name:28s} mean {s['mean']:6.2f}  median {s['median']:5.1f}  geo {s['geo']:5.2f}  "
            f"<=10 {s['within10']:.3f}  n={s['n']}  {'' if not picks else picks}  [{time.time() - t0:.0f}s]")

    report("random (expected)", random_expectation())
    base_k = {f: int(d["k"][f]) for f in range(NF)}
    tk = all_topk(lambda s, qs: s)
    S_base = np.zeros((N, NQ))
    for f in range(NF):
        S_base[FOLD == f] = tk[base_k[f]][FOLD == f]
    report("baseline (CV-chosen k)", rank2(S_base))
    Rtk = {k: rank2(S) for k, S in tk.items()}
    report("topk, k nested", *nested(Rtk))
    if QUICK:
        return

    # spatial smoothing of class probabilities (region smoothing)
    var = {}
    for w, size in itertools.product([0, 0.1, 0.25, 0.5, 0.75], [3, 5]):
        lb, la = smoothed_logp(LB, w, size), smoothed_logp(LA, w, size)
        for k, S in all_topk(lambda s, qs: patch_scores(qs, lb, la)).items():
            var[(w, size, k)] = rank2(S)
        del lb, la
    report("smooth class probs", *nested(var))

    # smoothing the joint (same-patch) map
    var = {}
    for size in [3, 5]:
        for k, S in all_topk(lambda s, qs: box(s.exp(), size).clamp_min(1e-12).log()).items():
            var[(size, k)] = rank2(S)
    report("smooth joint map", *nested(var))

    # connected regions
    var = {t: rank2(component_scores(t)) for t in [0.02, 0.05, 0.1, 0.2, 0.4]}
    report("strongest region mass", *nested(var))

    # pair level, on top of the baseline
    D = descriptors()
    for dn, Dm in D.items():
        var = {(kk, a): rank2(propagate(S_base, Dm, kk, a)) for kk in [3, 5, 10] for a in [0, 0.03, 0.1, 0.25, 0.5, 1.0]}
        report(f"propagate kNN [{dn}]", *nested(var))
        var = {lam: rank2(mmr(S_base, Dm, lam)) for lam in [0, 0.03, 0.1, 0.25, 0.5, 1.0]}
        report(f"mmr [{dn}]", *nested(var))

    log("--- interactive protocol (user labels each inspected pair) ---")
    report("feedback off (= baseline)", feedback(S_base, D["hist"], 0, 0))
    for dn, Dm in D.items():
        var = {(b, g): feedback(S_base, Dm, b, g) for b in [0, 0.5, 1, 2, 4] for g in [0, 0.5, 1, 2]}
        report(f"feedback [{dn}]", *nested(var))

    Dq = query_descriptors()
    auc_sim, auc_sc, n_auc = hit_similarity_auc(S_base, Dq)
    log(f"diagnostic, pairs ranked 5-40 after the 1st hit: AUC cosine-to-hit {auc_sim:.3f} vs AUC score {auc_sc:.3f} (n={n_auc})")
    rows["auc_hit_similarity"] = {"cosine": auc_sim, "score": auc_sc, "n": n_auc}
    var = {(b, 0): feedback(S_base, Dq, b, 0) for b in [0, 0.1, 0.25, 0.5, 1, 2, 4]}
    for b in [0.25, 0.5, 1, 2, 4]:
        rows[f"feedback qdesc beta={b} (fixed)"] = {k: float(v) for k, v in summary(var[(b, 0)]).items()}
        log(f"   beta={b}: geo {summary(var[(b, 0)])['geo']:.2f} mean {summary(var[(b, 0)])['mean']:.2f}")
    report("feedback [query-specific]", *nested(var))

    log("--- paired vs baseline: mean dlog(rank) [95% CI over queries] ---")
    base = allR["baseline (CV-chosen k)"]
    for name, R in allR.items():
        if name.startswith(("random", "baseline")):
            continue
        dm, lo, hi = paired(base, R)
        rows[name]["dlog_vs_base"] = [dm, lo, hi]
        log(f"{name:28s} {dm:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    np.savez(OUT / "clustering_rank2_R.npz", **{k: v for k, v in allR.items()})

    (OUT / "clustering_rank2.json").write_text(json.dumps(rows, indent=1))
    log(f"wrote {OUT / 'clustering_rank2.json'}")


if __name__ == "__main__":
    sys.exit(main())
