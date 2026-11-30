"""Is the shared space a good map? Diagnostics of the clustering methods on held-out pairs.

For each method, fitted on the training folds and evaluated on ALL 1024 patches of the held-out pairs:

  region accuracy    argmax membership vs the patch label, per date (micro and class-balanced)
  date mixing        domain classifier: can a linear model tell 2015 from recent among UNCHANGED
                     patches, in the space? (0.5 = dates fully mixed). Features standardised,
                     logistic regression with C in {0.01, 1, 100} (best reported), 2-fold split
                     by pair. For clusterings also the date purity of components: mean
                     |2 * share_2015 - 1| weighted by size (0 = every component holds both dates
                     equally, 1 = every component one date)
  date controls      the same classifier, and the Mahalanobis distance between the two dates'
                     mean (pooled within-date covariance, Ledoit-Wolf), in spaces of EQUAL
                     dimension that use no labels: PCA-18, PCA-64, three random 18-d projections,
                     next to raw 1024-d and LDA-18. Separates "LDA removes the date shift" from
                     "any 18-d projection is harder to classify"
  stillness          AUC of the move distance ||z_recent - z_2015|| for changed vs unchanged
                     patches (1 = changed patches always move more); stay rate = share of
                     unchanged patches whose region (argmax) is the same at both dates
  move accuracy      changed patches whose label changes: share with (region 2015, region recent)
                     = (true before, true after)
  move ratio         median move of changed / unchanged patches (scale-free, unlike the medians)

Usage: uv run python scripts/cluster_diagnostics.py [--folds-used 1] [--align shared] [--methods ...]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np
import torch
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from change_retrieval.clustering import METHODS, ClusterFromTo, PatchSample, Space
from change_retrieval.data import ROOT, PairIndex
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups
from change_retrieval.patches import PatchStore


def balanced_acc(pred, y):
    cls = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in cls]))


C_GRID = [0.01, 1.0, 100.0]


def domain_acc(Z: np.ndarray, d: np.ndarray, groups: np.ndarray) -> dict:
    """Held-out accuracy of a linear date classifier, per C and best; folds split by pair."""
    acc = {}
    for C in C_GRID:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        acc[C] = float(cross_val_score(clf, Z, d, groups=groups, cv=GroupKFold(2)).mean())
    return {"best": max(acc.values()), "per_C": acc}


def mahalanobis_shift(Z: np.ndarray, d: np.ndarray) -> float:
    """Distance between the two dates' means in units of the pooled within-date covariance."""
    Zc = np.concatenate([Z[d == t] - Z[d == t].mean(0) for t in (0, 1)])
    P = LedoitWolf().fit(Zc).precision_
    diff = Z[d == 1].mean(0) - Z[d == 0].mean(0)
    return float(np.sqrt(diff @ P @ diff))


def unchanged_points(store: PatchStore, te: np.ndarray, rng, per_pair: int = 64):
    """Both dates of up to per_pair random UNCHANGED patches of each held-out pair:
    (raw embeddings [2, n, D] fp16, pair row [n])."""
    E, rows = [], []
    for i in te:
        u = np.flatnonzero(~store.changed[i])
        keep = rng.permutation(u)[:per_pair]
        E.append(np.asarray(store.emb[i])[:, keep])
        rows.append(np.full(len(keep), i))
    return np.concatenate(E, 1), np.concatenate(rows)


def date_controls(store: PatchStore, sample: PatchSample, tr, te, seed: int = 0, max_n: int = 20000) -> dict:
    """Date classifier and Mahalanobis shift in label-free spaces of equal dimension."""
    rng = np.random.default_rng(seed)
    X, y, date, _ = sample.points(tr, 120_000, seed)
    raw = Space("raw").fit(X, y, date)
    spaces = {"raw_1024": raw, "lda_18": Space("lda", seed=seed).fit(X, y, date),
              "pca_18": Space("pca", 18, seed=seed).fit(X, y, date), "pca_64": Space("pca", 64, seed=seed).fit(X, y, date)}
    del X
    E, rows = unchanged_points(store, te, rng)
    sub = rng.permutation(E.shape[1])[: max_n // 2]
    E, rows = E[:, sub], rows[sub]
    d = np.r_[np.zeros(len(rows)), np.ones(len(rows))]
    g = np.r_[rows, rows]
    out = {}
    with torch.no_grad():
        Zraw = torch.cat([raw.transform(E[0], 0), raw.transform(E[1], 1)])
        feats = {n: torch.cat([sp.transform(E[0], 0), sp.transform(E[1], 1)]).cpu().numpy() for n, sp in spaces.items()}
        for r in range(3):  # random Gaussian 18-d projections of the standardised raw space
            P = torch.as_tensor(np.random.default_rng(1000 + r).normal(size=(Zraw.shape[1], 18)), dtype=torch.float32)
            feats[f"random_18_seed{r}"] = (Zraw.cpu() @ P).numpy()
    for n, Z in feats.items():
        out[n] = {"domain_acc": domain_acc(Z, d, g), "mahalanobis_shift": mahalanobis_shift(Z, d)}
        print(f"    {n:<18} date acc {out[n]['domain_acc']['best']:.3f}  shift {out[n]['mahalanobis_shift']:.2f}", flush=True)
    return out


def diagnose(m: ClusterFromTo, store: PatchStore, te: np.ndarray, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    p0, p1, dist, z0s, z1s, grp = [], [], [], [], [], []
    with torch.no_grad():
        for i in te:
            z0, z1 = m.embed_pair(int(i))
            p0.append(m.regions.log_member(z0).argmax(1).cpu().numpy())
            p1.append(m.regions.log_member(z1).argmax(1).cpu().numpy())
            dist.append((z1 - z0).norm(dim=1).cpu().numpy())
            keep = rng.choice(1024, 64, replace=False)  # subsample for the domain classifier
            z0s.append((z0[keep].cpu().numpy(), keep, int(i)))
            z1s.append(z1[keep].cpu().numpy())
            grp.append(np.full(len(keep), int(i)))
    p0, p1, dist = np.concatenate(p0), np.concatenate(p1), np.concatenate(dist)
    yb, ya, ch = store.before[te].ravel(), store.after[te].ravel(), store.changed[te].ravel()

    out = {
        "acc_2015": float((p0 == yb).mean()), "acc_recent": float((p1 == ya).mean()),
        "bal_acc_2015": balanced_acc(p0, yb), "bal_acc_recent": balanced_acc(p1, ya),
        "stillness_auc": float(roc_auc_score(ch, dist)),
        "stay_rate_unchanged": float((p0[~ch] == p1[~ch]).mean()),
    }
    moved = ch & (yb != ya)
    out["move_acc"] = float(((p0 == yb) & (p1 == ya))[moved].mean())
    out["median_move_unchanged"] = float(np.median(dist[~ch]))
    out["median_move_changed"] = float(np.median(dist[ch]))
    out["move_ratio"] = out["median_move_changed"] / out["median_move_unchanged"]

    # domain classifier on unchanged patches (both dates of the same patches)
    Z0 = np.concatenate([z for z, _, _ in z0s])
    Z1 = np.concatenate(z1s)
    unch = np.concatenate([~store.changed[i][k] for _, k, i in z0s])
    G = np.concatenate(grp)[unch]
    sub = rng.permutation(unch.sum())[:10000]  # same patches at both dates
    Z = np.concatenate([Z0[unch][sub], Z1[unch][sub]])
    d = np.r_[np.zeros(len(sub)), np.ones(len(sub))]
    dom = domain_acc(Z, d, np.r_[G[sub], G[sub]])
    out["domain_acc"], out["domain_acc_per_C"] = dom["best"], dom["per_C"]
    out["mahalanobis_shift"] = mahalanobis_shift(Z, d)

    # date purity of components (unsupervised regions only)
    if m.regions.kind in ("kmeans", "gmm"):
        X, _, date, _ = m.sample.points(te, max_points=200_000, seed=seed)
        with torch.no_grad():
            Zs = m.space.transform_many(X, date)
            a = m.regions.assign(Zs).cpu().numpy()
        n = np.bincount(a, minlength=m.regions.K)
        n15 = np.bincount(a[date == 0], minlength=m.regions.K)
        share = n15[n > 0] / n[n > 0]
        out["date_purity"] = float((np.abs(2 * share - 1) * n[n > 0]).sum() / n.sum())
        out["components_used"] = int((n > 0).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--folds-used", type=int, default=1, help="how many outer folds to diagnose")
    ap.add_argument("--link-m", type=float, default=5000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--align", default="shared", choices=["shared", "per_date"])
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    args = ap.parse_args()

    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    folds = spatial_folds(spatial_groups(load_coords(index.ids), args.link_m), args.folds, args.seed)
    store = PatchStore()
    sample = PatchSample(store)
    res = {"date_controls": {}}
    for f, (tr, te) in enumerate(folds[: args.folds_used]):
        print(f"date controls, fold {f + 1}", flush=True)
        res["date_controls"][f"fold{f + 1}"] = date_controls(store, sample, tr, te, args.seed + f)
    for name in args.methods:
        per = []
        for f, (tr, te) in enumerate(folds[: args.folds_used]):
            m = ClusterFromTo(queries, name, align=args.align, store=store, sample=sample, seed=args.seed).fit(None, tr, index)
            per.append(diagnose(m, store, te, args.seed + f))
        res[name] = {k: float(np.mean([p[k] for p in per])) for k in per[0] if not isinstance(per[0][k], dict)}
        res[name]["domain_acc_per_C"] = per[0]["domain_acc_per_C"]  # first fold
        print(name, {k: round(v, 3) for k, v in res[name].items() if isinstance(v, float)}, flush=True)
    out = ROOT / "outputs" / f"cluster_diag_{args.align}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"args": vars(args), "diagnostics": res}, indent=1))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
