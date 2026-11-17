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


def test_linear_multilabel_matches_sklearn_optimum():
    from sklearn.linear_model import LogisticRegression

    from change_retrieval.models import LinearMultiLabel

    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 10))
    y = (X[:, 0] + 0.5 * rng.normal(size=200) > 1).astype(bool)
    wd = 0.05
    m = LinearMultiLabel(weight_decay=wd).fit(X, y[:, None])
    Xs = (X - X.mean(0)) / X.std(0, ddof=1)
    pw = (~y).sum() / y.sum()
    ref = LogisticRegression(C=1 / (2 * wd * len(X)), class_weight={0: 1, 1: pw}, tol=1e-10, max_iter=10_000).fit(Xs, y)
    w = m.W.detach().cpu().numpy()[:, 0]
    assert np.corrcoef(w, ref.coef_[0])[0, 1] > 0.9999


def test_expected_random_ap_single_positive_is_harmonic():
    from change_retrieval.evaluation import expected_random_ap

    n = 50
    exact = sum(1 / k for k in range(1, n + 1)) / n
    assert abs(expected_random_ap(n, 1, draws=20000) - exact) < 0.005


def test_oracle_ceiling_shows_cross_talk():
    from change_retrieval.models import OracleFromTo

    index = PairIndex(ids=["p", "x", "n"], transitions=[[(10, 1)], [(10, 5), (7, 1)], []])
    S = OracleFromTo(queries=[(10, 1)]).fit(None, None, index).score(None, np.arange(3))
    assert S[0, 0] == S[1, 0] == 2 and S[2, 0] == 0  # the cross-talk pair ties the true positive


def test_backoff_probe_with_huge_decay_follows_factorized_ranking():
    from change_retrieval.models import BackoffProbe

    rng = np.random.default_rng(0)
    n = 120
    trans = [[(10, 1)] if i % 3 == 0 else [(7, 5)] if i % 3 == 1 else [] for i in range(n)]
    index = PairIndex(ids=[str(i) for i in range(n)], transitions=trans)
    feats = {k: rng.normal(size=(n, 6)).astype("float32") for k in ["chg1", "chg2"]}
    feats["change_stats"] = rng.normal(size=(n, 3)).astype("float32")
    for i, t in enumerate(trans):  # make the classes linearly visible
        if t:
            feats["chg1"][i, 0] += 3 if t[0][0] == 10 else -3
            feats["chg2"][i, 1] += 3 if t[0][1] == 1 else -3
    q = [(10, 1), (7, 5)]
    tr, te = np.arange(0, 90), np.arange(90, n)
    m = BackoffProbe(q, weight_decay=1e6).fit(feats, tr, index)
    S, F = m.score(feats, te), m.fact.score(feats, te)
    for j in range(2):  # W shrunk to ~0 -> same ranking as the factorized prior
        assert np.corrcoef(np.argsort(np.argsort(S[:, j])), np.argsort(np.argsort(F[:, j])))[0, 1] > 0.99
