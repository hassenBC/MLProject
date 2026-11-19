"""OOF patch scores with SVM-style heads: linear L2-SVM, or RBF-approximating random Fourier features."""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from change_retrieval.data import PairIndex
from change_retrieval.evaluation import fold_metrics, load_coords, spatial_folds, spatial_groups
from change_retrieval.patches import CLASS_IDS, COL, DEVICE, LinearHead, PatchStore
from qualitative import OUT, latest_cv_with

CHUNK = 4096
C = len(CLASS_IDS)


class Head(LinearHead):
    """LinearHead with loss "ce" or "hinge" (one-vs-rest squared hinge), chunked standardisation stats."""

    def fit(self, X, y, n_out: int = C):
        X = torch.as_tensor(X, dtype=torch.float16, device=DEVICE)
        n = len(X)
        self.mu = sum(X[s:s + CHUNK].float().sum(0) for s in range(0, n, CHUNK)) / n
        var = sum((X[s:s + CHUNK].float() - self.mu).square().sum(0) for s in range(0, n, CHUNK)) / (n - 1)
        self.sd = var.sqrt() + 1e-6
        y = torch.as_tensor(y, device=DEVICE)
        self.W = torch.zeros(X.shape[1], n_out, device=DEVICE, requires_grad=True)
        if self.loss == "ce":
            counts = torch.bincount(y, minlength=n_out).float()
            self.b = torch.log((counts + 1) / (counts.sum() + n_out)).clone().requires_grad_(True)
        else:
            self.b = torch.zeros(n_out, device=DEVICE, requires_grad=True)
        opt = torch.optim.LBFGS([self.W, self.b], lr=1, max_iter=self.max_iter, tolerance_grad=1e-7,
                                tolerance_change=1e-9, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            total = 0.0
            for s in range(0, n, self.chunk):
                z, t = self._z(X[s:s + self.chunk]), y[s:s + self.chunk]
                if self.loss == "ce":
                    l = F.cross_entropy(z, t, reduction="sum")
                else:  # t = +1 for the true class, -1 otherwise; sum over classes
                    l = F.relu(1 - (2 * F.one_hot(t, n_out) - 1) * z).square().sum()
                (l / n).backward()
                total += l.item() / n
            reg = self.wd * (self.W**2).sum(0).mean()
            reg.backward()
            return torch.tensor(total + reg.item())

        opt.step(closure)
        self.W, self.b = self.W.detach(), self.b.detach()
        return self

    @torch.no_grad()
    def scores(self, X) -> torch.Tensor:
        X = torch.as_tensor(X, dtype=torch.float16, device=DEVICE)
        return torch.cat([self._z(X[s:s + self.chunk]) for s in range(0, len(X), self.chunk)])


class RFF:
    """Standardise -> PCA(256) -> random Fourier features of an RBF kernel, fitted on training patches only."""

    def __init__(self, emb, dim, seed=0, pca_dim=256):
        rng = np.random.default_rng(seed)
        sub = np.sort(rng.choice(len(emb), size=min(50000, len(emb)), replace=False))
        x = torch.as_tensor(emb[sub], dtype=torch.float32, device=DEVICE)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        x = (x - self.mu) / self.sd
        V = torch.pca_lowrank(x, q=pca_dim, center=False, niter=3)[2]
        z = x[torch.as_tensor(rng.choice(len(x), size=min(2000, len(x)), replace=False), device=DEVICE)] @ V
        d2 = torch.cdist(z, z).square()
        med = d2[torch.triu_indices(len(z), len(z), 1, device=DEVICE).unbind()].median()
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        Wr = torch.randn(pca_dim, dim, device=DEVICE, generator=g) * math.sqrt(2 / med.item())  # N(0, 2*gamma)
        self.VW = V @ Wr
        self.b = torch.rand(dim, device=DEVICE, generator=g) * 2 * math.pi
        self.scale = math.sqrt(2 / dim)
        del x, z, d2

    @torch.no_grad()
    def __call__(self, x):
        out = torch.empty(len(x), len(self.b), dtype=torch.float16, device=DEVICE)
        for s in range(0, len(x), CHUNK):
            xx = torch.as_tensor(x[s:s + CHUNK], dtype=torch.float16, device=DEVICE).float()
            out[s:s + CHUNK] = (self.scale * torch.cos(((xx - self.mu) / self.sd) @ self.VW + self.b)).half()
        return out


def fit_heads(args, store, idx, wds):
    """Per date: (feature transform, {wd: head}), fitted on patches sampled from the pairs idx."""
    emb, yb, ya, _ = store.sample(idx, n_changed=192, n_other=64, seed=0)
    out = []
    for date, y in enumerate((yb, ya)):
        tf = RFF(emb[date], args.rff_dim) if args.head != "svm" else None
        x = tf(emb[date]) if tf else torch.as_tensor(emb[date], dtype=torch.float16, device=DEVICE)
        loss = "ce" if args.head == "rff_lr" else "hinge"
        out.append((tf, {wd: Head(loss, wd).fit(x, y) for wd in wds}))
        del x
        torch.cuda.empty_cache()
    del emb
    return out


@torch.no_grad()
def transform(fitted, date, x):
    tf = fitted[date][0]
    return tf(x) if tf else torch.as_tensor(x, dtype=torch.float16, device=DEVICE)


@torch.no_grad()
def select_wd(args, store, index, queries, tr, groups, seed):
    itr, iva = spatial_folds(groups[tr], k=4, seed=seed + 100)[0]
    itr, iva = tr[itr], tr[iva]
    fitted = fit_heads(args, store, itr, args.wd_grid)
    qa = torch.tensor([COL[q[0]] for q in queries], device=DEVICE)
    qb = torch.tensor([COL[q[1]] for q in queries], device=DEVICE)
    S = {wd: [] for wd in args.wd_grid}
    for i in iva:
        pair = store.pair(int(i))
        xb, xa = transform(fitted, 0, pair[0]), transform(fitted, 1, pair[1])
        for wd in args.wd_grid:
            lb = F.log_softmax(fitted[0][1][wd].scores(xb), 1)
            la = F.log_softmax(fitted[1][1][wd].scores(xa), 1)
            S[wd].append((lb[:, qa] + la[:, qb]).topk(8, 0).values.mean(0).cpu().numpy())
    Y = index.relevance(queries, iva)
    aps = {wd: np.nanmean(fold_metrics(np.stack(S[wd]), Y)["AP"]) for wd in args.wd_grid}
    print("inner AP by wd:", {wd: round(float(v), 4) for wd, v in aps.items()}, flush=True)
    del fitted
    torch.cuda.empty_cache()
    return max(args.wd_grid, key=lambda wd: aps[wd])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--head", choices=["svm", "rff_lr", "rff_svm"], required=True)
    ap.add_argument("--rff-dim", type=int, default=2048)
    ap.add_argument("--wd-grid", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1, 1.0, 10.0])
    args = ap.parse_args()
    cv = json.loads(latest_cv_with("patch_from_to").read_text())
    a, params = cv["args"], cv["chosen_params"]["patch_from_to"]
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= a["min_total"]]
    groups = spatial_groups(load_coords(index.ids), a["link_m"])
    folds = spatial_folds(groups, a["folds"], a["seed"])
    store = PatchStore()
    assert store.ids == index.ids, "patch cache is stale: rerun scripts/cache_patches.py"
    zb = np.zeros((len(index.ids), 1024, C), np.float16)
    za, lb, la = np.zeros_like(zb), np.zeros_like(zb), np.zeros_like(zb)
    fold_of, chosen = np.zeros(len(index.ids), int), []
    for f, (tr, te) in enumerate(folds):
        t = time.time()
        print(f"fold {f + 1}/{len(folds)} starting ({args.head})", flush=True)
        wd = select_wd(args, store, index, queries, tr, groups, a["seed"])
        chosen.append(wd)
        print(f"fold {f + 1} wd={wd} selected in {time.time() - t:.0f} s", flush=True)
        fitted = fit_heads(args, store, tr, [wd])
        with torch.no_grad():
            for i in te:
                pair = store.pair(int(i))
                for date, (z_out, l_out) in enumerate(((zb, lb), (za, la))):
                    z = fitted[date][1][wd].scores(transform(fitted, date, pair[date]))
                    z_out[i] = z.cpu().numpy()
                    l_out[i] = F.log_softmax(z, 1).cpu().numpy()
        fold_of[te] = f
        del fitted
        torch.cuda.empty_cache()
        print(f"fold {f + 1}/{len(folds)} done in {time.time() - t:.0f} s (wd={wd})", flush=True)
    np.savez(OUT / f"oof_patch_logp_{args.head}.npz", lb=lb, la=la, zb=zb, za=za, fold=fold_of,
             queries=np.array(queries), k=np.array([p["k"] for p in params]), class_ids=np.array(CLASS_IDS),
             wd=np.array(chosen))


if __name__ == "__main__":
    main()
