"""Change retrieval by clustering: both dates in ONE embedding space, one region per class.

Instead of a before head and an after head, every patch embedding (2015 and recent) is placed in
a single shared space, where land-cover classes occupy regions (prototypes, clusters, mixture
components). One region model then describes both dates: it gives every point a soft membership
log m(class | z). A change is a patch that moved between regions:

    s_p(a -> b) = log m(a | z_2015) + log m(b | z_recent) + beta * log ||z_recent - z_2015||

"it sat in region a, it now sits in region b, and it moved". Pair score = mean of the top-k patch
scores, as in PatchFromTo. Only the embeddings are used; labels only build or name the regions.

A method = a SPACE (where the points go) + REGIONS (how the space is cut into classes):

    spaces    raw   L2-normalised, standardised 1024-d embeddings
              pca   unsupervised linear projection (dim)
              lda   linear discriminant projection (<= n_classes - 1 dims): squeezes within-class
                    spread, so training it on both dates also squeezes the date shift
              nca   linear map trained so that same-class patches are neighbours (NCA loss)
    regions   proto       one centroid per class (supervised)
              multiproto  k-means inside each class, several centroids per class (supervised)
              kmeans      k-means on all points, clusters named by their label mix (unsupervised)
              gmm         Gaussian mixture on all points, components named likewise (unsupervised)

Every region model is a set of components with log P(component | z) and log P(class | component):
    log m(class | z) = logsumexp_k [ log P(k | z) + log P(class | k) ]
    log P(k | z)     = log_softmax_k( energy_k(z) / T + log prior_k )
with energy = -||z - c_k||^2 for centroids and the Gaussian log-density for the GMM. The prior
(1 / m_c for multi-prototypes, the mixture weights for the GMM) sits outside the temperature, so
it keeps its meaning whatever T is. T is fitted on the training points (label likelihood), so
memberships are calibrated probabilities rather than raw distances.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar

from .data import PROCESSED, PairIndex, Transition
from .patches import COL, DEVICE, N_CLASSES, PatchStore

LOG_FLOOR = np.log(1e-8)  # membership floor: classes without any training point are never -inf


# ------------------------------------------------------------------ training sample


class PatchSample:
    """Fixed sample of training patches from every pair, cached once on disk.

    Per pair: up to n_changed changed + n_other other patches, drawn with a per-pair seed, so a
    pair's sample does not depend on which fold it is in. A fold then just selects its pairs,
    instead of re-reading 800 pairs (3 GB) from the patch cache for every fit.
    """

    def __init__(self, store: PatchStore, n_changed: int = 192, n_other: int = 64, seed: int = 0,
                 cache: bool = True):
        path = PROCESSED / f"cluster_sample_{n_changed}_{n_other}_{seed}.npz"
        if cache and path.exists():
            d = np.load(path)
            assert list(d["ids"]) == store.ids, f"{path.name} is stale: delete it"
            self.rows, self.cols, self.emb = d["rows"], d["cols"], d["emb"]
        else:
            rows, cols = [], []
            for i in range(len(store.ids)):
                rng = np.random.default_rng([seed, i])
                ch, ot = np.flatnonzero(store.changed[i]), np.flatnonzero(~store.changed[i])
                pick = np.sort(np.concatenate([rng.permutation(ch)[:n_changed], rng.permutation(ot)[:n_other]]))
                rows.append(np.full(len(pick), i))
                cols.append(pick)
            self.rows, self.cols = np.concatenate(rows), np.concatenate(cols)
            self.emb = np.empty((2, len(self.rows), store.emb.shape[-1]), np.float16)
            s = 0
            for i, c in zip(range(len(store.ids)), cols):
                self.emb[:, s:s + len(c)] = np.asarray(store.emb[i])[:, c]
                s += len(c)
            if cache:
                np.savez(path, ids=np.array(store.ids), rows=self.rows, cols=self.cols, emb=self.emb)
        self.before = store.before[self.rows, self.cols]
        self.after = store.after[self.rows, self.cols]
        self.changed = store.changed[self.rows, self.cols]

    def points(self, pairs: np.ndarray, max_points: int, seed: int = 0):
        """Pooled points of both dates from `pairs`: (X [n, D] fp16, class [n], date [n], patch id [n]).

        Subsampled to at most max_points with a per-class cap (rare classes are kept whole), so
        a few dominant classes do not fill the fitting budget.
        """
        j = np.flatnonzero(np.isin(self.rows, pairs))
        date = np.repeat([0, 1], len(j))
        jj = np.concatenate([j, j])
        y = np.concatenate([self.before[j], self.after[j]])
        keep = capped_subsample(y, max_points, seed)
        date, jj, y = date[keep], jj[keep], y[keep]
        order = np.lexsort((jj, date))
        date, jj, y = date[order], jj[order], y[order]
        X = np.concatenate([self.emb[0, jj[date == 0]], self.emb[1, jj[date == 1]]])
        return X, y, date, jj


def capped_subsample(y: np.ndarray, max_total: int, seed: int = 0) -> np.ndarray:
    """Indices with at most `cap` points per class, cap chosen so the total is <= max_total."""
    if len(y) <= max_total:
        return np.arange(len(y))
    counts = np.bincount(y)
    lo, hi = 1, int(counts.max())
    while lo < hi:  # largest cap with sum(min(n_c, cap)) <= max_total
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if np.minimum(counts, mid).sum() <= max_total else (lo, mid - 1)
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.permutation(np.flatnonzero(y == c))[:lo] for c in np.flatnonzero(counts)]))


# ------------------------------------------------------------------ spaces


class Space:
    """Shared space for both dates: L2 normalisation, standardisation, then a linear map.

    align="shared": one mean/std for both dates (the plain shared space).
    align="per_date": each date standardised with its own statistics (removes a global offset
    between dates, e.g. brightness or sensor), then the same map.
    """

    def __init__(self, kind: str = "raw", dim: int | None = None, align: str = "shared", seed: int = 0,
                 nca_steps: int = 1500, nca_batch: int = 1024):
        assert kind in ("raw", "pca", "lda", "nca") and align in ("shared", "per_date")
        self.kind, self.dim, self.align, self.seed = kind, dim, align, seed
        self.nca_steps, self.nca_batch = nca_steps, nca_batch

    def _norm(self, X) -> torch.Tensor:
        X = torch.as_tensor(X, device=DEVICE).float()
        return X / X.norm(dim=1, keepdim=True).clamp(min=1e-6)

    def fit(self, X: np.ndarray, y: np.ndarray, date: np.ndarray):
        Xn = torch.cat([self._norm(X[s:s + 32768]).cpu() for s in range(0, len(X), 32768)])  # CPU, float32
        d = torch.as_tensor(date)
        if self.align == "per_date":
            self.mu = torch.stack([Xn[d == t].mean(0) for t in (0, 1)]).to(DEVICE)
            self.sd = torch.stack([Xn[d == t].std(0) for t in (0, 1)]).to(DEVICE) + 1e-6
        else:
            self.mu = Xn.mean(0).expand(2, -1).to(DEVICE)
            self.sd = (Xn.std(0) + 1e-6).expand(2, -1).to(DEVICE)
        Xs = (Xn - self.mu.cpu()[d]) / self.sd.cpu()[d]
        del Xn
        if self.kind == "raw":
            self.P = None
        elif self.kind == "pca":
            g = torch.Generator().manual_seed(self.seed)
            sub = Xs[torch.randperm(len(Xs), generator=g)[:60000]]
            _, _, V = torch.linalg.svd(sub - sub.mean(0), full_matrices=False)
            self.P = V[: self.dim].T.contiguous().to(DEVICE)
        elif self.kind == "lda":
            from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

            lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Xs.numpy(), y)
            dim = min(self.dim or 10**9, len(np.unique(y)) - 1)
            self.P = torch.as_tensor(lda.scalings_[:, :dim], dtype=torch.float32, device=DEVICE)
        else:
            self.P = self._fit_nca(Xs, torch.as_tensor(y))
        return self

    def _fit_nca(self, Xs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Linear NCA: maximise, in class-balanced batches, the probability that a point's
        softmax neighbour (over squared distances in the projected space) shares its class."""
        g = torch.Generator().manual_seed(self.seed)
        dim = self.dim or 64
        sub = Xs[torch.randperm(len(Xs), generator=g)[:30000]]
        _, S, V = torch.linalg.svd(sub - sub.mean(0), full_matrices=False)
        # PCA-whitened start, scaled so that typical squared distances are O(1)
        W0 = V[:dim].T / (S[:dim] / np.sqrt(len(sub))) / np.sqrt(dim)
        W = W0.to(DEVICE).requires_grad_(True)
        opt = torch.optim.Adam([W], lr=1e-3)
        w = torch.bincount(y).float().pow(-0.5)[y]  # class-balanced (sqrt) sampling
        self.nca_losses = []
        for step in range(self.nca_steps):
            b = torch.multinomial(w, self.nca_batch, replacement=True, generator=g)
            Z = Xs[b].to(DEVICE) @ W
            yb = y[b].to(DEVICE)
            D = torch.cdist(Z, Z).pow(2)
            eye = torch.eye(len(b), dtype=torch.bool, device=DEVICE)
            logp = F.log_softmax(-D.masked_fill(eye, float("inf")), 1)
            same = (yb[:, None] == yb[None, :]) & ~eye
            has = same.any(1)
            loss = -torch.logsumexp(logp.masked_fill(~same, -float("inf")), 1)[has].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % 100 == 0:
                self.nca_losses.append(loss.item())
        return W.detach()

    @torch.no_grad()
    def transform(self, X, date: int | np.ndarray) -> torch.Tensor:
        """Points of one date (int) or with per-row dates (array) -> [n, d] float32 on DEVICE."""
        Xn = self._norm(X)
        if isinstance(date, (int, np.integer)):
            Xs = (Xn - self.mu[date]) / self.sd[date]
        else:
            t = torch.as_tensor(date, device=DEVICE)
            Xs = (Xn - self.mu[t]) / self.sd[t]
        return Xs if self.P is None else Xs @ self.P

    def transform_many(self, X: np.ndarray, date: np.ndarray, chunk: int = 32768) -> torch.Tensor:
        return torch.cat([self.transform(X[s:s + chunk], date[s:s + chunk]) for s in range(0, len(X), chunk)])


# ------------------------------------------------------------------ regions


def sqdist(Z: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    return ((Z * Z).sum(1, keepdim=True) - 2 * Z @ C.T + (C * C).sum(1)).clamp(min=0)


def kmeans(X: torch.Tensor, k: int, iters: int = 30, seed: int = 0, chunk: int = 65536):
    """Lloyd's k-means on DEVICE with k-means++ initialisation (on a subsample). -> (centres, assignment)."""
    n = len(X)
    k = min(k, n)
    g = torch.Generator(device=X.device).manual_seed(seed)
    sub = X[torch.randperm(n, generator=g, device=X.device)[:20000]]
    C = sub[torch.randint(len(sub), (1,), generator=g, device=X.device)]
    d2 = sqdist(sub, C)[:, 0]
    for _ in range(k - 1):
        i = torch.multinomial(d2 / d2.sum() if d2.sum() > 0 else torch.ones_like(d2), 1, generator=g)
        C = torch.cat([C, sub[i]])
        d2 = torch.minimum(d2, sqdist(sub, sub[i])[:, 0])
    for _ in range(iters):
        a = torch.cat([sqdist(X[s:s + chunk], C).argmin(1) for s in range(0, n, chunk)])
        cnt = torch.bincount(a, minlength=k)
        sums = torch.zeros_like(C).index_add_(0, a, X)
        C = torch.where((cnt > 0)[:, None], sums / cnt.clamp(min=1)[:, None], C)
    a = torch.cat([sqdist(X[s:s + chunk], C).argmin(1) for s in range(0, n, chunk)])
    return C, a


class Regions:
    """Class regions in the space: components with log P(k | z) and a map log P(class | k).

    proto:       one centroid per class present in the training points
    multiproto:  per class, k-means with m_c = clip(round(sqrt(n_c / 100)), 1, max_per_class)
                 centroids; component prior 1 / m_c, so every class has the same total prior
    kmeans:      n_components clusters on all points, ignoring labels; P(class | k) = label
                 mix of the cluster (smoothed)
    gmm:         Gaussian mixture (full covariances) on all points, named like kmeans
    """

    def __init__(self, kind: str = "proto", n_components: int = 64, max_per_class: int = 8, alpha: float = 0.1,
                 seed: int = 0):
        assert kind in ("proto", "multiproto", "kmeans", "gmm")
        self.kind, self.K, self.max_pc, self.alpha, self.seed = kind, n_components, max_per_class, alpha, seed

    def fit(self, Z: torch.Tensor, y: np.ndarray):
        yt = torch.as_tensor(y, device=Z.device)
        present = np.unique(y)
        if self.kind == "proto":
            self.C = torch.stack([Z[yt == c].mean(0) for c in present])
            self.logprior = torch.zeros(len(present), device=Z.device)
            self.logmap = self._onehot(present)
        elif self.kind == "multiproto":
            cents, prior, owner = [], [], []
            for c in present:
                Zc = Z[yt == c]
                m = int(np.clip(round(np.sqrt(len(Zc) / 100)), 1, self.max_pc))
                Cc = kmeans(Zc, m, seed=self.seed + int(c))[0] if m > 1 else Zc.mean(0, keepdim=True)
                cents.append(Cc)
                prior += [-np.log(len(Cc))] * len(Cc)
                owner += [c] * len(Cc)
            self.C = torch.cat(cents)
            self.logprior = torch.tensor(prior, dtype=torch.float32, device=Z.device)
            self.logmap = self._onehot(np.array(owner))
        elif self.kind == "kmeans":
            self.C, a = kmeans(Z, self.K, seed=self.seed)
            self.logprior = torch.zeros(len(self.C), device=Z.device)
            self.logmap = self._name(a, yt, len(self.C))
        else:
            from sklearn.mixture import GaussianMixture

            g = torch.Generator().manual_seed(self.seed)
            sub = torch.randperm(len(Z), generator=g)[:40000].to(Z.device)
            gm = GaussianMixture(self.K, covariance_type="full", reg_covar=1e-4, max_iter=100,
                                 random_state=self.seed).fit(Z[sub].cpu().numpy())
            self.mean = torch.as_tensor(gm.means_, dtype=torch.float32, device=Z.device)
            self.L = torch.as_tensor(gm.precisions_cholesky_, dtype=torch.float32, device=Z.device)  # [K, d, d]
            d = Z.shape[1]
            self.gconst = torch.log(torch.diagonal(self.L, dim1=1, dim2=2)).sum(1) - 0.5 * d * np.log(2 * np.pi)
            self.logprior = torch.as_tensor(np.log(gm.weights_), dtype=torch.float32, device=Z.device)
            a = self.assign(Z)
            self.logmap = self._name(a, yt, self.K)
        self.T = 1.0
        self._fit_temperature(Z, yt)
        return self

    def _onehot(self, owner: np.ndarray) -> torch.Tensor:
        m = torch.full((len(owner), N_CLASSES), float(LOG_FLOOR), device=DEVICE)
        m[torch.arange(len(owner)), torch.as_tensor(owner, device=DEVICE)] = 0.0
        return m

    def _name(self, a: torch.Tensor, y: torch.Tensor, K: int) -> torch.Tensor:
        """log P(class | component) from the label mix of the points assigned to each component."""
        counts = torch.zeros(K, N_CLASSES, device=y.device).index_put_((a, y), torch.ones(len(y), device=y.device), accumulate=True)
        self.counts = counts
        return torch.log((counts + self.alpha) / (counts + self.alpha).sum(1, keepdim=True))

    def energy(self, Z: torch.Tensor) -> torch.Tensor:
        """Log-affinity of each point to each component, without the prior, [n, K]:
        -squared distance (centroids) or the Gaussian log-density (GMM)."""
        if self.kind == "gmm":
            y = torch.einsum("nd,kde->nke", Z, self.L) - torch.einsum("kd,kde->ke", self.mean, self.L)[None]
            return -0.5 * (y * y).sum(2) + self.gconst
        return -sqdist(Z, self.C)

    def log_component(self, Z: torch.Tensor, T: float | None = None) -> torch.Tensor:
        """log P(k | z) = log_softmax(energy / T + log prior): the prior is not tempered."""
        return F.log_softmax(self.energy(Z) / (self.T if T is None else T) + self.logprior, 1)

    @torch.no_grad()
    def assign(self, Z: torch.Tensor, chunk: int = 8192) -> torch.Tensor:
        """Hard assignment to the most probable component (T = 1), [n]."""
        return torch.cat([(self.energy(Z[s:s + chunk]) + self.logprior).argmax(1) for s in range(0, len(Z), chunk)])

    @torch.no_grad()
    def log_member(self, Z: torch.Tensor, T: float | None = None, chunk: int = 4096) -> torch.Tensor:
        """log m(class | z), [n, N_CLASSES]."""
        out = []
        for s in range(0, len(Z), chunk):
            lk = self.log_component(Z[s:s + chunk], T)
            out.append(torch.logsumexp(lk[:, :, None] + self.logmap[None], 1).clamp(min=LOG_FLOOR))
        return torch.cat(out)

    @torch.no_grad()
    def _fit_temperature(self, Z: torch.Tensor, y: torch.Tensor, n: int = 20000):
        g = torch.Generator().manual_seed(self.seed)
        sub = torch.randperm(len(Z), generator=g)[:n].to(Z.device)
        Zs, ys = Z[sub], y[sub]
        E = torch.cat([self.energy(Zs[s:s + 4096]) for s in range(0, len(Zs), 4096)])
        scale = float((E - E.mean(1, keepdim=True)).std()) + 1e-6

        def nll(logT):
            lk = F.log_softmax(E / np.exp(logT) + self.logprior, 1)
            lm = torch.logsumexp(lk[:, :, None] + self.logmap[None], 1)
            return -float(lm[torch.arange(len(ys)), ys].mean())

        r = minimize_scalar(nll, bounds=(np.log(scale) - 8, np.log(scale) + 8), method="bounded")
        self.T, self.train_nll = float(np.exp(r.x)), float(r.fun)


# ------------------------------------------------------------------ ranker

METHODS = {
    # name: (space kind, space dim, regions kind, n_components)
    "cluster_proto": ("raw", None, "proto", None),
    "cluster_lda_proto": ("lda", None, "proto", None),
    "cluster_lda_multiproto": ("lda", None, "multiproto", None),
    "cluster_kmeans": ("raw", None, "kmeans", 128),
    "cluster_gmm": ("pca", 64, "gmm", 64),
    "cluster_nca_proto": ("nca", 64, "proto", None),
    # fill the space x region grid: unsupervised regions inside the LDA space
    "cluster_lda_kmeans": ("lda", None, "kmeans", 128),
    "cluster_lda_gmm": ("lda", None, "gmm", 64),
    # control: label-free projection to the LDA's dimension (18), same prototypes
    "cluster_pca18_proto": ("pca", 18, "proto", None),
}


class ClusterFromTo:
    """Pair ranker: one shared space + class regions, a change = a move between regions.

    fit(feats, idx, index) / score(feats, idx) follow the interface of models.py rankers;
    `feats` is ignored (patch data come from the PatchStore and the PatchSample).
    top_k and beta only change scoring, so they can be scanned without refitting: patch
    memberships are cached per pair.
    """

    def __init__(self, queries: list[Transition], method: str = "cluster_lda_proto", top_k: int = 8,
                 beta: float = 0.0, align: str = "shared", max_points: int = 120_000,
                 store: PatchStore | None = None, sample: PatchSample | None = None, seed: int = 0,
                 n_components: int | None = None):
        kind, dim, regions, K = METHODS[method]
        self.queries, self.method, self.k, self.beta, self.seed = queries, method, top_k, beta, seed
        self.space = Space(kind, dim, align, seed)
        self.regions = Regions(regions, n_components or K or 64, seed=seed)
        self.max_points = max_points
        self.store = store or PatchStore()
        self.sample = sample or PatchSample(self.store)
        self.a = torch.tensor([COL[q[0]] for q in queries])
        self.b = torch.tensor([COL[q[1]] for q in queries])
        self._cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def fit(self, feats, idx, index: PairIndex):
        assert self.store.ids == index.ids, "patch cache is stale: rerun scripts/cache_patches.py"
        X, y, date, _ = self.sample.points(np.asarray(idx), self.max_points, self.seed)
        self.space.fit(X, y, date)
        Z = self.space.transform_many(X, date)
        del X
        self.regions.fit(Z, y)
        self._cache = {}
        return self

    @torch.no_grad()
    def embed_pair(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Both dates of pair row i in the shared space: ([1024, d], [1024, d]) on DEVICE."""
        e = np.asarray(self.store.emb[i])
        return self.space.transform(e[0], 0), self.space.transform(e[1], 1)

    @torch.no_grad()
    def patch_terms(self, i: int):
        """(log m(class | z_2015), log m(class | z_recent), log ||move||) for pair row i, cached on CPU."""
        if i not in self._cache:
            z0, z1 = self.embed_pair(i)
            lm0, lm1 = self.regions.log_member(z0), self.regions.log_member(z1)
            move = 0.5 * torch.log((z1 - z0).pow(2).sum(1) + 1e-6)
            self._cache[i] = (lm0.cpu(), lm1.cpu(), move.cpu())
        return self._cache[i]

    def patch_scores(self, i: int) -> torch.Tensor:
        """[1024 patches, n_queries] patch-level log-scores for pair row i."""
        lm0, lm1, move = self.patch_terms(i)
        return lm0[:, self.a] + lm1[:, self.b] + self.beta * move[:, None]

    def score(self, feats, idx):
        return np.stack([self.patch_scores(int(i)).topk(self.k, dim=0).values.mean(0).numpy() for i in idx])
