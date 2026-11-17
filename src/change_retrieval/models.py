"""Simple classifiers on pooled pair embeddings (no image decoding).

All rankers follow `fit(feats, train_idx, index)` / `score(feats, test_idx) -> [n_test, n_queries]`
where `feats` is the dict loaded from data/processed/features.npz.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from .data import CLASSES, PairIndex, Transition

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class LinearMultiLabel:
    """Independent L2-regularized logistic regressions, one per output, trained jointly on GPU.

    The BCE loss decomposes per output, so this equals one-vs-rest logistic regression with
    a shared weight decay. Positives are re-weighted (neg/pos, capped) for class imbalance.
    """

    def __init__(self, weight_decay: float = 1e-2, max_iter: int = 500, tol: float = 1e-7, max_pos_weight: float = 50.0, seed: int = 0):
        self.wd, self.max_iter, self.tol, self.max_pw, self.seed = weight_decay, max_iter, tol, max_pos_weight, seed

    def fit(self, X: np.ndarray, Y: np.ndarray, offset: np.ndarray | None = None) -> "LinearMultiLabel":
        """offset: optional [n, n_outputs] prior score added to the logits with a learned,
        unpenalized per-output scale alpha (logit = X W + b + alpha * offset). Weight decay then
        shrinks W towards 0, i.e. towards the prior: a back-off model."""
        torch.manual_seed(self.seed)
        X = torch.as_tensor(X, dtype=torch.float32, device=DEVICE)
        Y = torch.as_tensor(Y, dtype=torch.float32, device=DEVICE)
        off = None if offset is None else torch.as_tensor(offset, dtype=torch.float32, device=DEVICE)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        X = (X - self.mu) / self.sd
        pos = Y.sum(0)
        pw = ((len(Y) - pos) / pos.clamp(min=1)).clamp(max=self.max_pw)
        self.W = torch.zeros(X.shape[1], Y.shape[1], device=DEVICE, requires_grad=True)
        # bias initialised at the log-odds of the (smoothed) prior
        prior = (pos + 0.5) / (len(Y) + 1)
        self.b = torch.log(prior / (1 - prior)).clone().requires_grad_(True)
        params = [self.W, self.b]
        self.alpha = None
        if off is not None:
            self.off_mu, self.off_sd = off.mean(0), off.std(0) + 1e-6
            off = (off - self.off_mu) / self.off_sd
            self.alpha = torch.ones(Y.shape[1], device=DEVICE, requires_grad=True)
            params.append(self.alpha)
        # Full-batch L-BFGS: the objective is convex, so this converges to the unique optimum
        # (Adam at a fixed lr oscillated around it for large weight decay).
        opt = torch.optim.LBFGS(params, lr=1, max_iter=self.max_iter, tolerance_grad=self.tol,
                                tolerance_change=self.tol * 1e-2, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            z = X @ self.W + self.b + (0 if off is None else self.alpha * off)
            loss = F.binary_cross_entropy_with_logits(z, Y, pos_weight=pw) + self.wd * (self.W**2).sum(0).mean()
            loss.backward()
            return loss

        self.final_loss = opt.step(closure).item()
        return self

    @torch.no_grad()
    def logits(self, X: np.ndarray, offset: np.ndarray | None = None) -> np.ndarray:
        X = (torch.as_tensor(X, dtype=torch.float32, device=DEVICE) - self.mu) / self.sd
        z = X @ self.W + self.b
        if self.alpha is not None:
            off = (torch.as_tensor(offset, dtype=torch.float32, device=DEVICE) - self.off_mu) / self.off_sd
            z = z + self.alpha * off
        return z.cpu().numpy()


def pair_features(feats: dict, kind: str) -> np.ndarray:
    if kind == "chg":  # change-weighted pooling of both dates + difference
        return np.concatenate([feats["chg1"], feats["chg2"], feats["chg2"] - feats["chg1"], feats["change_stats"]], 1)
    if kind == "mean":
        return np.concatenate([feats["mean1"], feats["mean2"], feats["mean2"] - feats["mean1"]], 1)
    raise ValueError(kind)


class RandomRanker:
    def __init__(self, queries: list[Transition], seed: int = 0):
        self.queries, self.rng = queries, np.random.default_rng(seed)

    def fit(self, feats, idx, index):
        return self

    def score(self, feats, idx):
        return self.rng.random((len(idx), len(self.queries)))


class ChangeMagnitudeRanker:
    """Class-agnostic: mean patch cosine distance, identical ranking for every query."""

    def __init__(self, queries: list[Transition]):
        self.queries = queries

    def fit(self, feats, idx, index):
        return self

    def score(self, feats, idx):
        return np.repeat(feats["change_stats"][idx, :1], len(self.queries), 1)


class PerTransitionProbe:
    """One logistic regression per query transition on pooled pair features.

    Transitions with no positive in the training fold get a constant score (= prior).
    """

    def __init__(self, queries: list[Transition], weight_decay: float = 1e-2, features: str = "chg"):
        self.queries, self.wd, self.kind = queries, weight_decay, features

    def fit(self, feats, idx, index: PairIndex):
        Y = index.relevance(self.queries, idx)
        self.clf = LinearMultiLabel(self.wd).fit(pair_features(feats, self.kind)[idx], Y)
        return self

    def score(self, feats, idx):
        return self.clf.logits(pair_features(feats, self.kind)[idx])


class FactorizedFromTo:
    """Score(a -> b) = log P(some change starts from a) + log P(some change ends in b).

    Two multi-label classifiers over the 17 classes, trained on every pair:
      from-head: target[c] = 1 if the pair has any transition c -> *, input = date-1 features
      to-head:   target[c] = 1 if the pair has any transition * -> c, input = date-2 features
    Each class head sees far more positives than any single transition, and any (a, b)
    combination can be queried, including transitions never seen in training.

    Known limitation: a pair with a -> c and d -> b scores high for a -> b (the two heads are
    not tied to the same region). Patch-level scoring is the fix.
    """

    def __init__(self, queries: list[Transition], weight_decay: float = 1e-2, inputs: str = "split", mode: str = "both"):
        """inputs: "split" (each head sees its own date, change-weighted, + change info),
        "joint" (both heads see all change features), "mean" (each head sees only the global
        mean of its own date: pure land-cover presence, no change localisation).
        mode: "both" (a and b), "from_only" (ignore b), "to_only" (ignore a); ablations."""
        self.queries, self.wd, self.inputs, self.mode = queries, weight_decay, inputs, mode
        self.classes = sorted(CLASSES)
        self.col = {c: i for i, c in enumerate(self.classes)}

    def _x(self, feats, idx, head):
        if self.inputs == "split":  # from-head sees date 1, to-head sees date 2 (+ change info)
            own = feats["chg1"] if head == "from" else feats["chg2"]
            return np.concatenate([own, feats["chg2"] - feats["chg1"], feats["change_stats"]], 1)[idx]
        if self.inputs == "mean":
            return (feats["mean1"] if head == "from" else feats["mean2"])[idx]
        return pair_features(feats, "chg")[idx]  # both heads see everything

    def _targets(self, index: PairIndex, idx):
        Yf = np.zeros((len(idx), len(self.classes)), bool)
        Yt = np.zeros_like(Yf)
        for r, i in enumerate(idx):
            for a, b in index.transitions[i]:
                Yf[r, self.col[a]] = Yt[r, self.col[b]] = True
        return Yf, Yt

    def fit(self, feats, idx, index: PairIndex):
        Yf, Yt = self._targets(index, idx)
        self.f = LinearMultiLabel(self.wd).fit(self._x(feats, idx, "from"), Yf)
        self.t = LinearMultiLabel(self.wd).fit(self._x(feats, idx, "to"), Yt)
        return self

    def score(self, feats, idx):
        lf = F.logsigmoid(torch.as_tensor(self.f.logits(self._x(feats, idx, "from")))).numpy()
        lt = F.logsigmoid(torch.as_tensor(self.t.logits(self._x(feats, idx, "to")))).numpy()
        a = [self.col[q[0]] for q in self.queries]
        b = [self.col[q[1]] for q in self.queries]
        if self.mode == "from_only":
            return lf[:, a]
        if self.mode == "to_only":
            return lt[:, b]
        return lf[:, a] + lt[:, b]


class BackoffProbe:
    """Per-transition probe that backs off to the factorized from/to score.

    logit(a -> b | pair) = alpha_ab * s_fact(a -> b) + w_ab . x + b_ab
    s_fact is the FactorizedFromTo score; w_ab is a per-transition correction learned on the
    pair features and shrunk to 0 by weight decay. Frequent transitions can learn their own
    pattern; rare ones (2-6 training positives) stay close to the shared from/to prior.

    The offset for training pairs is computed by cross-fitting (k inner folds: each training
    pair is scored by a factorized model that did not see it), otherwise the factorized score
    would be over-confident on its own training data and the correction would learn nothing.
    """

    def __init__(self, queries: list[Transition], weight_decay: float = 1e-2, fact_wd: float = 1.0, k_inner: int = 4, seed: int = 0):
        self.queries, self.wd, self.fact_wd, self.k, self.seed = queries, weight_decay, fact_wd, k_inner, seed

    def fit(self, feats, idx, index: PairIndex):
        idx = np.asarray(idx)
        off = np.zeros((len(idx), len(self.queries)))
        parts = np.array_split(np.random.default_rng(self.seed).permutation(len(idx)), self.k)
        for p in parts:  # cross-fitted factorized scores on the training pairs
            rest = np.setdiff1d(np.arange(len(idx)), p)
            off[p] = FactorizedFromTo(self.queries, self.fact_wd).fit(feats, idx[rest], index).score(feats, idx[p])
        self.fact = FactorizedFromTo(self.queries, self.fact_wd).fit(feats, idx, index)
        Y = index.relevance(self.queries, idx)
        self.clf = LinearMultiLabel(self.wd).fit(pair_features(feats, "chg")[idx], Y, offset=off)
        return self

    def score(self, feats, idx):
        return self.clf.logits(pair_features(feats, "chg")[idx], offset=self.fact.score(feats, idx))


class OracleFromTo(FactorizedFromTo):
    """Upper bound of the factorized scoring rule: the from/to heads replaced by ground truth.

    Score(a -> b) = [pair has some a -> *] + [pair has some * -> b]. It still confuses
    a pair with a -> c and d -> b for a -> b (cross-talk), which caps its AP below 1.
    Uses test labels: a ceiling, not a method.
    """

    def fit(self, feats, idx, index: PairIndex):
        self.index = index
        return self

    def score(self, feats, idx):
        Yf, Yt = self._targets(self.index, idx)
        a = [self.col[q[0]] for q in self.queries]
        b = [self.col[q[1]] for q in self.queries]
        return Yf[:, a].astype(float) + Yt[:, b].astype(float)


class FactorizedNoCrossTalk(FactorizedFromTo):
    """Analysis only: FactorizedFromTo with every label-level cross-talk negative removed.

    A cross-talk negative for a -> b is a pair with some a -> * and some * -> b but not a -> b.
    Such pairs are pushed to the bottom of the ranking (uses test labels). The gap to
    FactorizedFromTo is the most that fixing label-level cross-talk could gain.
    """

    def fit(self, feats, idx, index: PairIndex):
        self.index = index
        return super().fit(feats, idx, index)

    def score(self, feats, idx):
        S = super().score(feats, idx)
        Yf, Yt = self._targets(self.index, idx)
        a = [self.col[q[0]] for q in self.queries]
        b = [self.col[q[1]] for q in self.queries]
        pos = self.index.relevance(self.queries, idx)
        xt = Yf[:, a] & Yt[:, b] & ~pos
        return np.where(xt, S.min() - 1e3, S)
