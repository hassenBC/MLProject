"""Retrieval metrics. A query is a transition; the database is the set of image pairs."""

from __future__ import annotations

import numpy as np


def average_precision(scores: np.ndarray, relevant: np.ndarray) -> float:
    """AP of the ranking induced by `scores` (higher = more relevant). NaN if no relevant items."""
    relevant = np.asarray(relevant, dtype=bool)
    n_rel = relevant.sum()
    if n_rel == 0:
        return float("nan")
    order = np.argsort(-np.asarray(scores), kind="stable")
    rel_sorted = relevant[order]
    hits = np.cumsum(rel_sorted)
    precision_at_hit = hits[rel_sorted] / (np.flatnonzero(rel_sorted) + 1)
    return float(precision_at_hit.sum() / n_rel)


def precision_recall_at_k(scores: np.ndarray, relevant: np.ndarray, k: int) -> tuple[float, float]:
    relevant = np.asarray(relevant, dtype=bool)
    k = min(k, len(scores))
    top = np.argsort(-np.asarray(scores), kind="stable")[:k]
    hits = relevant[top].sum()
    n_rel = relevant.sum()
    return float(hits / k), float(hits / n_rel) if n_rel else float("nan")


def retrieval_report(score_matrix: np.ndarray, relevance: np.ndarray, ks=(5, 10, 20)) -> dict:
    """Evaluate [n_pairs, n_queries] scores against a same-shape boolean relevance matrix.

    Returns macro-averaged metrics over queries, plus per-query AP.
    """
    assert score_matrix.shape == relevance.shape
    aps = np.array([average_precision(score_matrix[:, q], relevance[:, q]) for q in range(relevance.shape[1])])
    out = {"mAP": float(np.nanmean(aps)), "per_query_AP": aps.tolist()}
    # AP of a random ranking is ~ prevalence; report it as a reference point.
    out["random_mAP_ref"] = float(np.nanmean(np.where(relevance.sum(0) > 0, relevance.mean(0), np.nan)))
    for k in ks:
        pr = np.array([precision_recall_at_k(score_matrix[:, q], relevance[:, q], k) for q in range(relevance.shape[1])])
        out[f"P@{k}"] = float(np.nanmean(pr[:, 0]))
        out[f"R@{k}"] = float(np.nanmean(pr[:, 1]))
    return out
