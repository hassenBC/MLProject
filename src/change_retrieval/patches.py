"""Patch-level classifiers"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASSES, PROCESSED, PairIndex, Transition

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GRID, PATCH_PX = 32, 16
EMB_SHAPE = (2, GRID * GRID, 1024)  # (date, patch, dim)
CLASS_IDS = sorted(CLASSES)
COL = {c: i for i, c in enumerate(CLASS_IDS)}
N_CLASSES = len(CLASS_IDS)
CHANGE_THRESHOLD = 0.5


def patch_labels(lbl: np.ndarray, grid: int = GRID) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-patch (2015 class, recent class, changed fraction) from an LBL15 mask (H, W, 3)"""
    h, w, _ = lbl.shape
    ph, pw = h // grid, w // grid

    def to_patches(ch):
        return lbl[..., ch].reshape(grid, ph, grid, pw).transpose(0, 2, 1, 3).reshape(grid * grid, ph * pw)

    def majority(p):
        counts = np.zeros((p.shape[0], 256), np.int32)
        np.add.at(counts, (np.repeat(np.arange(p.shape[0]), p.shape[1]), p.ravel()), 1)
        return counts.argmax(1).astype(np.uint8)

    change = (to_patches(0) > 0).mean(1).astype(np.float16)
    return majority(to_patches(2)), majority(to_patches(1)), change


class PatchStore:
    """Read access to the cached patch embeddings and labels"""

    def __init__(self, processed=PROCESSED):
        self.emb = np.load(processed / "patch_emb.npy", mmap_mode="r")
        lab = np.load(processed / "patch_labels.npz")
        self.ids = list(lab["ids"])
        self.before = np.vectorize(COL.get)(lab["before"]).astype(np.int64)
        self.after = np.vectorize(COL.get)(lab["after"]).astype(np.int64)
        self.changed = lab["change"].astype(np.float32) >= CHANGE_THRESHOLD
        soft = processed / "patch_soft.npz"  # optional soft labels
        if soft.exists():
            s = np.load(soft)
            assert list(s["ids"]) == self.ids, "patch_soft.npz is stale: rerun scripts/exploration/cache_soft_labels.py"
            self.soft_before, self.soft_after = s["before"], s["after"]

    def pair(self, i: int, context: bool = False, window: int = 3) -> np.ndarray:
        """Patch features of pair row i"""
        e = np.asarray(self.emb[i])
        if not context:
            return e
        t = torch.as_tensor(e, dtype=torch.float32).reshape(2, GRID, GRID, -1).permute(0, 3, 1, 2)
        ctx = F.avg_pool2d(t, window, stride=1, padding=window // 2, count_include_pad=False)
        ctx = ctx.permute(0, 2, 3, 1).reshape(2, GRID * GRID, -1).numpy().astype(np.float16)
        return np.concatenate([e, ctx], axis=2)

    def sample(self, pairs: np.ndarray, n_changed: int, n_other: int, seed: int = 0, context: bool = False,
               window: int = 3, return_index: bool = False):
        """Training patches: up to n_changed changed + n_other other patches per pair
        return_index=True also returns the (pair row, patch) index of every sampled patch"""
        rng = np.random.default_rng(seed)
        rows, cols = [], []
        for i in pairs:
            ch = np.flatnonzero(self.changed[i])
            ot = np.flatnonzero(~self.changed[i])
            pick = np.concatenate([rng.permutation(ch)[:n_changed], rng.permutation(ot)[:n_other]])
            rows.append(np.full(len(pick), i))
            cols.append(pick)
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        order = np.lexsort((cols, rows))  # sorted access is much faster on the memmap
        rows, cols = rows[order], cols[order]
        e = np.concatenate([self.pair(r, context, window)[:, c] for r, c in _group(rows, cols)], axis=1)  # [2, n, D]
        out = (e, self.before[rows, cols], self.after[rows, cols], self.changed[rows, cols])
        return (*out, rows, cols) if return_index else out


def _group(rows, cols):
    starts = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]])
    ends = np.r_[starts[1:], len(rows)]
    for s, t in zip(starts, ends):
        yield rows[s], cols[s:t]


class LinearHead:
    """L2-regularized linear classifier on GPU, full-batch L-BFGS, inputs kept in float16"""

    def __init__(self, loss: str, weight_decay: float = 1e-3, max_iter: int = 300, chunk: int = 65536,
                 class_weight: np.ndarray | None = None):
        self.loss, self.wd, self.max_iter, self.chunk, self.cw = loss, weight_decay, max_iter, chunk, class_weight

    def fit(self, X: np.ndarray, y: np.ndarray, n_out: int = 1):
        X = torch.as_tensor(X, dtype=torch.float16, device=DEVICE)
        self.mu = X.float().mean(0)
        self.sd = X.float().std(0) + 1e-6
        y = torch.as_tensor(y, device=DEVICE)
        d = X.shape[1]
        self.W = torch.zeros(d, n_out, device=DEVICE, requires_grad=True)
        cw = None
        if self.loss == "ce" and self.cw is not None:
            cw = torch.as_tensor(self.cw, dtype=torch.float32, device=DEVICE)
            cw = cw / cw[y].mean()
        if self.loss in ("ce", "soft"):
            counts = torch.bincount(y, minlength=n_out).float() if self.loss == "ce" else y.float().sum(0)
            self.b = torch.log((counts + 1) / (counts.sum() + n_out)).clone().requires_grad_(True)
        else:
            p = (y.float().mean() * len(y) + 0.5) / (len(y) + 1)
            self.b = torch.log(p / (1 - p)).reshape(1).clone().requires_grad_(True)
        opt = torch.optim.LBFGS([self.W, self.b], lr=1, max_iter=self.max_iter, tolerance_grad=1e-7,
                                tolerance_change=1e-9, history_size=20, line_search_fn="strong_wolfe")
        n = len(y)

        def closure():
            opt.zero_grad()
            total = 0.0
            for s in range(0, n, self.chunk):
                z = self._z(X[s:s + self.chunk])
                t = y[s:s + self.chunk]
                if self.loss == "ce":
                    l = F.cross_entropy(z, t, weight=cw, reduction="sum") if cw is None else (cw[t] * F.cross_entropy(z, t, reduction="none")).sum()
                elif self.loss == "soft":
                    l = -(t.float() * F.log_softmax(z, 1)).sum()
                else:
                    l = F.binary_cross_entropy_with_logits(z[:, 0], t.float(), reduction="sum")
                (l / n).backward()
                total += l.item() / n
            reg = self.wd * (self.W**2).sum(0).mean()
            reg.backward()
            return torch.tensor(total + reg.item())

        opt.step(closure)
        return self

    def _z(self, Xh):
        return ((Xh.float() - self.mu) / self.sd) @ self.W + self.b

    @torch.no_grad()
    def log_proba(self, X) -> torch.Tensor:
        """log-probabilities: [n, n_out] for ce, [n] = log P(positive) for bce. Stays on device"""
        X = torch.as_tensor(X, device=DEVICE)
        out = []
        for s in range(0, len(X), self.chunk):
            z = self._z(X[s:s + self.chunk])
            out.append(F.log_softmax(z, 1) if self.loss in ("ce", "soft") else F.logsigmoid(z[:, 0]))
        return torch.cat(out)


class PatchFromTo:
    """Pair ranker built on patch-level before/after/change heads, pooled by top-k mean"""

    def __init__(self, queries: list[Transition], weight_decay: float = 1e-3, top_k: int = 8,
                 n_changed: int = 192, n_other: int = 64, use_change: bool = False, context: bool = False,
                 tied: bool = True, store: PatchStore | None = None, seed: int = 0,
                 soft: bool = False, balance: float = 0.0, shared: bool = False, ctx_before: int = 0,
                 lam: float = 1.0, gate_beta: float = 0.0, smooth_w: float = 0.0, move_beta: float = 0.0):
        assert not (shared and (ctx_before or context)), "shared head needs equal before/after inputs"
        self.queries, self.wd, self.k, self.context, self.tied = queries, weight_decay, top_k, context, tied
        self.n_changed, self.n_other, self.use_change, self.seed = n_changed, n_other, use_change, seed
        self.soft, self.balance, self.shared, self.ctx_before, self.lam = soft, balance, shared, ctx_before, lam
        self.gate_beta, self.smooth_w, self._gate_stats, self.move_beta = gate_beta, smooth_w, None, move_beta
        self.store = store or PatchStore()
        self.a = torch.tensor([COL[q[0]] for q in queries], device=DEVICE)
        self.b = torch.tensor([COL[q[1]] for q in queries], device=DEVICE)

    def _load(self, i: int) -> torch.Tensor:
        ctx = self.context or self.ctx_before > 0
        return torch.as_tensor(self.store.pair(i, ctx, self.ctx_before or 3), device=DEVICE)  # [2, 1024, D] fp16

    def _inputs(self, e):
        """(before-head input, after-head input) from [2, n, D] features"""
        xb = e[0]
        xa = e[1] if self.context else e[1][:, :1024]
        if self.shared:
            xb = torch.cat([torch.as_tensor(xb), torch.zeros(len(xb), 1, dtype=torch.float16, device=torch.as_tensor(xb).device)], 1)
            xa = torch.cat([torch.as_tensor(xa), torch.ones(len(xa), 1, dtype=torch.float16, device=torch.as_tensor(xa).device)], 1)
        return xb, xa

    def fit(self, feats, idx, index: PairIndex):
        assert self.store.ids == index.ids, "patch cache is stale: rerun scripts/cache_patches.py"
        self._train_idx, self._gate_stats = np.asarray(idx), None
        ctx = self.context or self.ctx_before > 0
        e, yb, ya, yc, rows, cols = self.store.sample(np.asarray(idx), self.n_changed, self.n_other, self.seed, ctx,
                                                      self.ctx_before or 3, return_index=True)
        xb, xa = self._inputs(torch.as_tensor(e))
        loss = "soft" if self.soft else "ce"
        tb = self.store.soft_before[rows, cols] if self.soft else yb
        ta = self.store.soft_after[rows, cols] if self.soft else ya
        cw = None
        if self.balance:
            counts = np.bincount(yb, minlength=N_CLASSES).astype(np.float64)
            cw = np.where(counts > 0, (counts.sum() / (N_CLASSES * np.maximum(counts, 1))) ** self.balance, 1.0)
        if self.shared:
            head = LinearHead(loss, self.wd).fit(torch.cat([xb, xa]), np.concatenate([tb, ta]), N_CLASSES)
            self.before = self.after = head
        else:
            self.before = LinearHead(loss if not self.balance else "ce", self.wd, class_weight=cw).fit(xb, yb if self.balance else tb, N_CLASSES)
            self.after = LinearHead(loss, self.wd).fit(xa, ta, N_CLASSES)
        if self.use_change:
            self.change = LinearHead("bce", self.wd).fit(np.concatenate([e[0][:, :1024], e[1][:, :1024]], 1), yc)
        return self

    @torch.no_grad()
    def patch_logprobs(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        """[1024 patches, n_classes] before / after terms of the patch score for pair row i:
        lam * log P_before and log P_after (plain log-probabilities when lam = 1)"""
        xb, xa = self._inputs(self._load(i))
        return self.lam * self.before.log_proba(xb), self.after.log_proba(xa)

    def _cos_change(self, i: int) -> torch.Tensor:
        """Cosine distance between the two embeddings of each patch"""
        e = torch.as_tensor(np.asarray(self.store.emb[i]), device=DEVICE).float()
        return 1 - F.cosine_similarity(e[0], e[1], dim=1)

    def move(self, i: int) -> torch.Tensor:
        """log ||x_now - x_15|| of each patch"""
        e = torch.as_tensor(np.asarray(self.store.emb[i]), device=DEVICE).float()
        return 0.5 * torch.log(((e[1] - e[0]) ** 2).sum(1) + 1e-6)

    def gate(self, i: int) -> torch.Tensor:
        """Cosine distance standardised on training pairs"""
        if self._gate_stats is None:
            rng = np.random.default_rng(self.seed)
            sub = rng.choice(self._train_idx, size=min(200, len(self._train_idx)), replace=False)
            g = torch.cat([self._cos_change(int(j)) for j in np.sort(sub)])
            self._gate_stats = (g.mean(), g.std())
        mu, sd = self._gate_stats
        return (self._cos_change(i) - mu) / sd

    @torch.no_grad()
    def post(self, s: torch.Tensor, i: int) -> torch.Tensor:
        """Add the movement and gate terms to the patch scores of pair i, then smooth"""
        if self.move_beta:
            s = s + self.move_beta * self.move(i)[:, None].to(s.dtype)
        if self.gate_beta:
            s = s + self.gate_beta * self.gate(i)[:, None]
        if self.smooth_w:
            p = s.float().exp().T.reshape(-1, 1, GRID, GRID)
            box = F.avg_pool2d(p, 3, stride=1, padding=1, count_include_pad=False)
            p = (1 - self.smooth_w) * p + self.smooth_w * box
            s = p.reshape(-1, GRID * GRID).T.clamp_min(1e-30).log()
        return s

    @torch.no_grad()
    def patch_scores(self, i: int) -> torch.Tensor:
        """[1024 patches, n_queries] patch-level log-scores for pair row i"""
        lb, la = self.patch_logprobs(i)
        s = self.post(lb[:, self.a] + la[:, self.b], i)
        if self.use_change:
            e = self._load(i)
        if self.use_change:
            s = s + self.change.log_proba(torch.cat([e[0, :, :1024], e[1, :, :1024]], 1))[:, None]
        return s

    @torch.no_grad()
    def score(self, feats, idx):
        out = []
        for i in idx:
            if self.tied:
                s = self.patch_scores(int(i))
                out.append(s.topk(self.k, dim=0).values.mean(0).cpu().numpy())
            else:
                lb, la = self.untied_scores(int(i))
                out.append((lb.topk(self.k, 0).values.mean(0) + la.topk(self.k, 0).values.mean(0)).cpu().numpy())
        return np.stack(out)

    @torch.no_grad()
    def untied_scores(self, i: int):
        lb, la = self.patch_logprobs(i)
        lb, la = lb[:, self.a], la[:, self.b]
        if self.use_change:
            e = self._load(i)
            lc = self.change.log_proba(torch.cat([e[0, :, :1024], e[1, :, :1024]], 1))[:, None]
            lb, la = lb + lc, la + lc
        return lb, la


class PatchOracle(PatchFromTo):
    """Ceiling of patch-level scoring: true patch labels instead of the heads (uses test labels)"""

    def fit(self, feats, idx, index):
        return self

    @torch.no_grad()
    def score(self, feats, idx):
        a, b = self.a.cpu().numpy(), self.b.cpu().numpy()
        out = []
        for i in idx:
            hit = (self.store.before[i][:, None] == a) & (self.store.after[i][:, None] == b) & self.store.changed[i][:, None]
            out.append(hit.sum(0).astype(float))  # number of patches showing the transition
        return np.stack(out)


class PatchMIL:
    """Patch-level tied scoring trained with PAIR labels only (multiple-instance learning)"""

    def __init__(self, queries: list[Transition], weight_decay: float = 0.1, top_k: int = 16, epochs: int = 40,
                 batch_pairs: int = 32, lr: float = 3e-3, max_pos_weight: float = 50.0,
                 store: PatchStore | None = None, seed: int = 0):
        self.queries, self.wd, self.k, self.epochs = queries, weight_decay, top_k, epochs
        self.bp, self.lr, self.max_pw, self.seed = batch_pairs, lr, max_pos_weight, seed
        self.store = store or PatchStore()
        self.a = torch.tensor([COL[q[0]] for q in queries], device=DEVICE)
        self.b = torch.tensor([COL[q[1]] for q in queries], device=DEVICE)

    def _pool(self, e: torch.Tensor, k: int) -> torch.Tensor:
        """e: [B, 2, 1024, D] fp16 -> pooled tied scores [B, n_queries]"""
        x0 = (e[:, 0].float() - self.mu) / self.sd
        x1 = (e[:, 1].float() - self.mu1) / self.sd1
        lb = F.log_softmax(x0 @ self.Wb + self.bb, -1)  # [B, P, C]
        la = F.log_softmax(x1 @ self.Wa + self.ba, -1)
        s = lb[:, :, self.a] + la[:, :, self.b]  # [B, P, Q]
        return s.topk(k, dim=1).values.mean(1)

    def fit(self, feats, idx, index: PairIndex):
        assert self.store.ids == index.ids, "patch cache is stale: rerun scripts/cache_patches.py"
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        idx = np.asarray(idx)
        Y = torch.as_tensor(index.relevance(self.queries, idx), dtype=torch.float32, device=DEVICE)
        # standardisation on training patches
        sub = rng.choice(idx, size=min(64, len(idx)), replace=False)
        smp = np.concatenate([np.asarray(self.store.emb[i]) for i in np.sort(sub)], axis=1).astype(np.float32)
        self.mu, self.sd = (torch.as_tensor(smp[0].mean(0), device=DEVICE), torch.as_tensor(smp[0].std(0) + 1e-6, device=DEVICE))
        self.mu1, self.sd1 = (torch.as_tensor(smp[1].mean(0), device=DEVICE), torch.as_tensor(smp[1].std(0) + 1e-6, device=DEVICE))
        d = smp.shape[2]
        self.Wb = torch.zeros(d, N_CLASSES, device=DEVICE, requires_grad=True)
        self.Wa = torch.zeros(d, N_CLASSES, device=DEVICE, requires_grad=True)
        self.bb = torch.zeros(N_CLASSES, device=DEVICE, requires_grad=True)
        self.ba = torch.zeros(N_CLASSES, device=DEVICE, requires_grad=True)
        self.scale = torch.ones(len(self.queries), device=DEVICE, requires_grad=True)
        prior = (Y.mean(0) * len(Y) + 0.5) / (len(Y) + 1)
        self.bias = torch.log(prior / (1 - prior)).clone().requires_grad_(True)
        pos = Y.sum(0)
        pw = ((len(Y) - pos) / pos.clamp(min=1)).clamp(max=self.max_pw)
        params = [self.Wb, self.Wa, self.bb, self.ba, self.scale, self.bias]
        opt = torch.optim.Adam(params, lr=self.lr)
        n_steps = self.epochs * int(np.ceil(len(idx) / self.bp))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps)  # decay to 0: no end-of-run oscillation
        # centre the initial pooled score
        self.offset = 2 * np.log(N_CLASSES)
        self.losses = []
        for ep in range(self.epochs):
            perm = rng.permutation(len(idx))
            tot = 0.0
            for s in range(0, len(idx), self.bp):
                bi = np.sort(perm[s:s + self.bp])
                e = torch.as_tensor(np.stack([np.asarray(self.store.emb[i]) for i in idx[bi]]), device=DEVICE)
                z = self.scale * (self._pool(e, self.k) + self.offset) + self.bias
                loss = F.binary_cross_entropy_with_logits(z, Y[bi], pos_weight=pw)
                loss = loss + self.wd * ((self.Wb**2).sum(0).mean() + (self.Wa**2).sum(0).mean())
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                tot += loss.item() * len(bi)
            self.losses.append(tot / len(idx))
        return self

    @torch.no_grad()
    def score(self, feats, idx):
        out = []
        idx = np.asarray(idx)
        for s in range(0, len(idx), self.bp):
            e = torch.as_tensor(np.stack([np.asarray(self.store.emb[i]) for i in idx[s:s + self.bp]]), device=DEVICE)
            out.append(self._pool(e, self.k).cpu().numpy())  # ranking only needs the pooled score
        return np.concatenate(out)
