"""Reference rankers. Each `.fit(X, Y)` on train pairs, `.score(X)` -> [n_pairs, n_queries]."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class RandomRanker:
    """Lower bound: random scores."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def fit(self, X, Y):
        self.n_queries = Y.shape[1]
        return self

    def score(self, X):
        return self.rng.random((len(X), self.n_queries))


class ChangeMagnitudeRanker:
    """Class-agnostic: ranks pairs by how much they changed, the same ranking for every query.

    Shows how much of the task is just "find pairs that changed at all".
    """

    def __init__(self, column: int = 0):
        self.column = column  # which change statistic to rank by

    def fit(self, X, Y):
        self.n_queries = Y.shape[1]
        return self

    def score(self, X):
        s = X[:, self.column]
        return np.repeat(s[:, None], self.n_queries, axis=1)


class LinearProbeRanker:
    """Supervised: one logistic regression per query transition on pooled pair features."""

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X, Y):
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.models = []
        for q in range(Y.shape[1]):
            m = LogisticRegression(C=self.C, max_iter=2000, class_weight="balanced")
            self.models.append(m.fit(Xs, Y[:, q]))
        return self

    def score(self, X):
        Xs = self.scaler.transform(X)
        return np.stack([m.decision_function(Xs) for m in self.models], axis=1)
