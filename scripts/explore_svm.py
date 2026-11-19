"""SVM paths for the pairs-to-second-hit metric (same metric and protocol as explore_clustering.py).

  ranksvm    learn-to-rank fusion: a linear pairwise-hinge ranker (RankSVM), shared by all queries,
             over pooling features of each (pair, query): top-k means at several k, 3x3-smoothed
             top-8, strongest-region mass, untied best "was a" / "is b". Trained on the other folds'
             out-of-fold features; C chosen by inner leave-one-fold-out on those folds.
  exemplar   interactive feedback: once the 1st hit is confirmed, fit a linear SVM (confirmed hits
             vs inspected wrong pairs + low-ranked pseudo-negatives) on query-specific top-patch
             DINO descriptors, re-rank the rest by rank score + beta * SVM margin; refit after
             every new label.

Optional argv[1]: an alternative OOF head dump (e.g. oof_patch_logp_svm.npz) -> pooling only,
with a temperature sweep on raw margins when the file has them.
"""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import torch
from sklearn.svm import LinearSVC

import explore_clustering as E

warnings.filterwarnings("ignore")
BASE_K = [int(k) for k in E.d["k"]]
BALANCED = False


def competitor_features(S):
    """[N, Q, 3]: how much query q beats the pair's other explanations (look-alike transitions).
    margin over all other queries, over queries with the same 'after' class (was it really a?),
    over queries with the same 'before' class (is it really b?). Standardised per fold and query."""
    Q = np.array(E.QUERIES)
    Z = E.zfold(S)  # rank scale, comparable across queries
    out = np.zeros((E.N, E.NQ, 3))
    for q in range(E.NQ):
        for c, m in enumerate([np.arange(E.NQ) != q, (Q[:, 1] == Q[q, 1]) & (Q[:, 0] != Q[q, 0]),
                               (Q[:, 0] == Q[q, 0]) & (Q[:, 1] != Q[q, 1])]):
            out[:, q, c] = Z[:, q] - (Z[:, m].max(1) if m.any() else Z[:, q] * 0 - 10)
    for f in range(E.NF):
        i = E.FOLD == f
        out[i] = (out[i] - out[i].mean(0)) / (out[i].std(0) + 1e-9)
    return out


def base_scores():
    tk = E.all_topk(lambda s, qs: s)
    S = np.zeros((E.N, E.NQ))
    for f in range(E.NF):
        S[E.FOLD == f] = tk[BASE_K[f]][E.FOLD == f]
    return S, tk


def features(tk):
    """[N, Q, F] pooling features, standardised per fold and query."""
    feats = [tk[k] for k in E.K_GRID]
    feats.append(E.all_topk(lambda s, qs: E.box(s.exp(), 3).clamp_min(1e-12).log())[8])
    feats.append(np.log(E.component_scores(0.2) + 1e-4))
    for lp, cls in [(E.LB, E.A), (E.LA, E.B)]:  # untied: best single-head evidence
        out = []
        for s in range(0, E.NQ, 16):
            qs = torch.arange(s, min(s + 16, E.NQ), device=E.DEV)
            out.append(lp[:, :, cls[qs]].float().topk(8, 1).values.mean(1).cpu())
        feats.append(torch.cat(out, 1).numpy())
    X = np.stack(feats, 2)
    for f in range(E.NF):
        i = E.FOLD == f
        X[i] = (X[i] - X[i].mean(0)) / (X[i].std(0) + 1e-9)
    return X


def pair_diffs(X, S, folds, rng, n_hard=30, n_rand=30):
    """Pairwise differences (pos - neg) for queries in `folds`; hard negatives = top of baseline."""
    D, Wt = [], []
    for f in folds:
        i = np.flatnonzero(E.FOLD == f)
        for q in np.flatnonzero(E.Y[i].sum(0) >= 1):
            y = E.Y[i, q]
            pos, neg = i[y], i[~y]
            hard = neg[np.argsort(-S[neg, q])[:n_hard]]
            rand = rng.choice(neg, min(n_rand, len(neg)), replace=False)
            negs = np.unique(np.concatenate([hard, rand]))
            d = (X[pos, q][:, None] - X[negs, q][None]).reshape(-1, X.shape[2])
            D.append(d)
            Wt.append(np.full(len(d), 1.0 / len(d)))  # every query counts equally
    D, Wt = np.concatenate(D), np.concatenate(Wt)
    Wt = Wt / Wt.mean() if BALANCED else np.ones_like(Wt)
    return np.concatenate([D, -D]), np.r_[np.ones(len(D)), -np.ones(len(D))], np.r_[Wt, Wt]


def ranksvm(X, S, C_grid=(1e-6, 1e-5, 1e-4, 1e-3)):
    rng = np.random.default_rng(0)

    def fit(folds, C):
        Dx, Dy, Dw = pair_diffs(X, S, folds, np.random.default_rng(0))
        return LinearSVC(C=C, loss="squared_hinge", fit_intercept=False, max_iter=5000).fit(Dx, Dy, sample_weight=Dw).coef_[0]

    def r2_on(w, f):
        Sf = np.full(S.shape, -np.inf)
        Sf[E.FOLD == f] = X[E.FOLD == f] @ w
        return E.rank2(Sf)[f]

    out, picks, ws = np.full((E.NF, E.NQ), np.nan), [], []
    for f in range(E.NF):
        other = [g for g in range(E.NF) if g != f]
        score = {C: np.nanmean(np.concatenate([np.log(r2_on(fit([h for h in other if h != g], C), g)) for g in other]))
                 for C in C_grid}
        C = min(score, key=score.get)
        w = fit(other, C)
        out[f] = r2_on(w, f)
        picks.append(C)
        ws.append(w)
        E.log(f"  ranksvm fold {f}: C={C}")
    return out, picks, np.array(ws)


def exemplar_feedback(S, Dq, beta, C=1.0, n_pseudo=40):
    Z, R = E.zfold(S), np.full((E.NF, E.NQ), np.nan)
    for f in range(E.NF):
        i = np.flatnonzero(E.FOLD == f)
        y = E.Y[i]
        for q in np.flatnonzero(y.sum(0) >= 2):
            z, X = Z[i, q], Dq[i, q]
            pseudo = np.argsort(z)[:n_pseudo]  # bottom of the ranking: almost surely wrong
            left = np.ones(len(i), bool)
            lab, hits, step, bonus = {}, 0, 0, np.zeros(len(i))
            while hits < 2:
                cur = np.where(left, z + beta * bonus, -np.inf)
                j = int(np.argmax(cur))
                left[j], step = False, step + 1
                lab[j] = bool(y[j, q])
                hits += lab[j]
                have_neg = n_pseudo > 0 or any(not v for v in lab.values())
                if hits >= 1 and beta > 0 and hits < 2 and have_neg:
                    idx = np.array(list(lab) + [p for p in pseudo if p not in lab])
                    t = np.array([lab.get(p, False) for p in idx])
                    m = LinearSVC(C=C, class_weight="balanced", max_iter=2000).fit(X[idx], t).decision_function(X)
                    bonus = (m - m.mean()) / (m.std() + 1e-9)
            R[f, q] = step
    return R


def extra():
    """Critic follow-ups: query-balanced RankSVM, cross-query competitor features, hard-negative exemplar SVM."""
    global BALANCED
    S, tk = base_scores()
    base = E.rank2(S)

    def rep(name, R, picks=""):
        s = E.summary(R)
        E.log(f"{name:44s} geo {s['geo']:5.2f} median {s['median']:4.1f} dlog " + "{:+.3f} [{:+.3f}, {:+.3f}]".format(*E.paired(base, R)) + f" {picks}")

    X = features(tk)
    comp = competitor_features(S)
    Cg = (1e-4, 1e-3, 1e-2, 1e-1)
    BALANCED = True
    two = X[:, :, [3, 7]]
    R, p, w = ranksvm(two, S, Cg); rep("balanced RankSVM {top8, smooth}", R, p)
    R, p, w = ranksvm(np.concatenate([two, comp], 2), S, Cg); rep("balanced RankSVM {top8, smooth} + competitors", R, p)
    E.log("   weights top8, smooth, vs-all, vs-same-after, vs-same-before: " + str(np.round(w.mean(0), 2)))
    R, p, w = ranksvm(np.concatenate([X, comp], 2), S, Cg); rep("balanced RankSVM all 11 + competitors", R, p)
    Dq = E.query_descriptors()
    var = {b: exemplar_feedback(S, Dq, b, n_pseudo=0) for b in [0, 0.25, 0.5, 1, 2]}
    rep("exemplar-SVM, inspected negatives only", *E.nested(var))


def main():
    if E.os.environ.get("EXTRA"):
        return extra()
    rows, base = {}, None
    S, tk = base_scores()
    base = E.rank2(S)

    def report(name, R, picks=None):
        s = E.summary(R)
        line = {k: float(v) for k, v in s.items()}
        if name != "baseline":
            line["dlog_vs_base"] = list(E.paired(base, R))
        rows[name] = line
        extra = "" if name == "baseline" else "dlog {:+.3f} [{:+.3f}, {:+.3f}]".format(*line["dlog_vs_base"])
        E.log(f"{name:34s} mean {s['mean']:6.2f} median {s['median']:4.1f} geo {s['geo']:5.2f} "
              f"<=10 {s['within10']:.3f}  {extra}  {picks or ''}")

    report("baseline", base)
    if E.QUICK:  # alternative heads: pooling (+ temperature on raw margins)
        report("topk, k nested", *E.nested({k: E.rank2(v) for k, v in tk.items()}))
        if "zb" in E.d.files:
            zb, za = (torch.tensor(E.d[k], device=E.DEV) for k in ("zb", "za"))
            var = {}
            for T in [0.25, 0.5, 1, 2, 4, 8]:
                lb = torch.log_softmax(zb.float() * T, 2).half()
                la = torch.log_softmax(za.float() * T, 2).half()
                for k, Sk in E.all_topk(lambda s, qs: E.patch_scores(qs, lb, la)).items():
                    var[(T, k)] = E.rank2(Sk)
                del lb, la
            report("temperature x k nested", *E.nested(var))
        return

    X = features(tk)
    R, picks, ws = ranksvm(X, S)
    report("RankSVM fusion of pooling features", R, picks)
    names = [f"top{k}" for k in E.K_GRID] + ["smooth3_top8", "region0.2", "best_was_a", "best_is_b"]
    rows["ranksvm_weights"] = {n: float(w) for n, w in zip(names, ws.mean(0))}
    E.log("  mean weights: " + ", ".join(f"{n} {w:+.2f}" for n, w in zip(names, ws.mean(0))))

    Dq = E.query_descriptors()
    var = {b: exemplar_feedback(S, Dq, b) for b in [0, 0.25, 0.5, 1, 2]}
    for b, Rb in var.items():
        E.log(f"   exemplar beta={b}: geo {E.summary(Rb)['geo']:.2f}")
    report("exemplar-SVM feedback", *E.nested(var))
    (E.OUT / "svm_rank2.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
