"""Inverted transition index"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

MISSING = -1e9  # score of an unlisted pair
ENTRY_BYTES = 8  # int32 pair id + float32 score


@dataclass
class TransitionIndex:
    n_classes: int
    k: int = 8
    top_m: int | None = None
    diag_competes: bool = False
    # (a, b) -> (pair rows, scores), sorted by decreasing score
    lists: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    _buf: dict[tuple[int, int], tuple[list[int], list[float]]] = field(default_factory=dict)

    def add(self, row: int, log_before: torch.Tensor, log_after: torch.Tensor, post=None) -> None:
        """Insert one pair. post: optional function applied to the patch scores before voting"""
        c = self.n_classes
        s = (log_before[:, :, None] + log_after[:, None, :]).reshape(len(log_before), c * c)  # s[p, a*c+b]
        if post is not None:
            s = post(s)
        diag = torch.eye(c, dtype=torch.bool, device=s.device).reshape(-1)
        k = min(self.k, len(s))
        pooled = s.topk(k, dim=0).values.mean(0)  # exact top-k mean for every (a, b)
        if self.top_m is None:
            member = ~diag
        else:
            vote = s if self.diag_competes else s.masked_fill(diag, float("-inf"))
            hit = torch.zeros_like(s, dtype=torch.bool)
            hit.scatter_(1, vote.topk(self.top_m, dim=1).indices, True)
            member = hit.any(0) & ~diag
        pooled = pooled.cpu().numpy()
        for t in torch.nonzero(member).flatten().cpu().tolist():
            rows, scores = self._buf.setdefault(divmod(t, c), ([], []))
            rows.append(row)
            scores.append(float(pooled[t]))

    def finalize(self) -> "TransitionIndex":
        for key, (rows, scores) in self._buf.items():
            order = np.argsort(-np.asarray(scores), kind="stable")
            self.lists[key] = (np.asarray(rows, np.int32)[order], np.asarray(scores, np.float32)[order])
        self._buf = {}
        return self

    def query(self, a_col: int, b_col: int, top: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Pairs (rows) and scores of cluster (a, b), best first; empty if no pair entered it"""
        rows, scores = self.lists.get((a_col, b_col), (np.empty(0, np.int32), np.empty(0, np.float32)))
        return (rows, scores) if top is None else (rows[:top], scores[:top])

    def score_matrix(self, rows: np.ndarray, queries_cols: list[tuple[int, int]]) -> np.ndarray:
        """Dense [len(rows), n_queries] scores for evaluation; pairs absent from a cluster get MISSING"""
        pos = {int(r): i for i, r in enumerate(rows)}
        S = np.full((len(rows), len(queries_cols)), MISSING)
        for q, (a, b) in enumerate(queries_cols):
            r, s = self.query(a, b)
            S[[pos[int(x)] for x in r], q] = s
        return S

    def n_entries(self) -> int:
        return sum(len(r) for r, _ in self.lists.values())

    def nbytes(self) -> int:
        return self.n_entries() * ENTRY_BYTES
