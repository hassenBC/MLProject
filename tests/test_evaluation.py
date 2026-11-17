import numpy as np

from change_retrieval.data import PairIndex
from change_retrieval.evaluation import fold_metrics, spatial_folds, spatial_groups
from change_retrieval.models import FactorizedFromTo


def test_spatial_groups_link_neighbours_only():
    xy = np.array([[0, 0], [100, 0], [10_000, 0], [10_050, 0], [50_000, 0]], float)
    g = spatial_groups(xy, link_m=500)
    assert g[0] == g[1] and g[2] == g[3] and len({g[0], g[2], g[4]}) == 3


def test_spatial_folds_never_split_a_group():
    rng = np.random.default_rng(0)
    groups = rng.integers(1, 40, size=300)
    folds = spatial_folds(groups, k=5, seed=1)
    seen = np.zeros(300, int)
    for tr, te in folds:
        assert not set(groups[tr]) & set(groups[te])
        seen[te] += 1
    assert (seen == 1).all()  # every pair is tested exactly once


def test_fold_metrics_nan_without_positives():
    S = np.array([[0.9, 0.1], [0.1, 0.2]])
    Y = np.array([[1, 0], [0, 0]], bool)
    m = fold_metrics(S, Y, k=1)
    assert m["AP"][0] == 1.0 and np.isnan(m["AP"][1])


def test_factorized_targets_and_unseen_query():
    index = PairIndex(ids=["a", "b", "c"], transitions=[[(10, 1)], [(7, 5), (10, 3)], []])
    m = FactorizedFromTo(queries=[(10, 1), (7, 3)])
    Yf, Yt = m._targets(index, np.arange(3))
    assert Yf[0, m.col[10]] and Yt[0, m.col[1]] and Yf[1, m.col[7]] and Yt[1, m.col[3]]
    assert not Yf[2].any() and not Yt[2].any()
    rng = np.random.default_rng(0)
    feats = {k: rng.normal(size=(3, 8)).astype("float32") for k in ["chg1", "chg2"]}
    feats["change_stats"] = rng.normal(size=(3, 3)).astype("float32")
    S = m.fit(feats, np.arange(3), index).score(feats, np.arange(3))
    assert S.shape == (3, 2) and np.isfinite(S).all()  # (7, 3) never seen as a transition, still scored
