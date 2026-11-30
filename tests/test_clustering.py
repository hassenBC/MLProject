import numpy as np
import torch

from change_retrieval.clustering import Regions, Space, capped_subsample, kmeans
from change_retrieval.patches import DEVICE


def blobs(n_per=300, d=16, classes=(0, 3, 5), seed=0):
    rng = np.random.default_rng(seed)
    centres = rng.normal(scale=4.0, size=(len(classes), d))
    X = np.concatenate([c + rng.normal(size=(n_per, d)) for c in centres]).astype(np.float32)
    y = np.repeat(np.array(classes), n_per)
    return X, y


def test_capped_subsample_keeps_rare_classes():
    y = np.r_[np.zeros(1000, int), np.ones(10, int), np.full(500, 2)]
    keep = capped_subsample(y, 300)
    assert len(keep) <= 300
    assert (y[keep] == 1).sum() == 10  # rare class kept whole
    assert abs((y[keep] == 0).sum() - (y[keep] == 2).sum()) <= 1  # cap applies equally


def test_kmeans_recovers_blobs():
    X, y = blobs()
    C, a = kmeans(torch.as_tensor(X, device=DEVICE), 3, seed=0)
    a = a.cpu().numpy()
    # every cluster is (almost) pure
    for k in range(3):
        assert np.bincount(y[a == k]).max() / (a == k).sum() > 0.95


def test_regions_membership_accuracy_all_kinds():
    X, y = blobs()
    Z = torch.as_tensor(X, device=DEVICE)
    for kind in ("proto", "multiproto", "kmeans", "gmm"):
        r = Regions(kind, n_components=6).fit(Z, y)
        lm = r.log_member(Z)
        assert lm.shape == (len(y), 19)
        assert (lm.argmax(1).cpu().numpy() == y).mean() > 0.95, kind
        # probabilities sum to ~1 (up to the floor on absent classes)
        assert torch.allclose(lm.exp().sum(1), torch.ones(len(y), device=DEVICE), atol=1e-3)


def test_space_shared_and_lda_projection():
    X, y = blobs(d=32)
    date = np.tile([0, 1], len(y) // 2 + 1)[: len(y)]
    sp = Space("lda").fit(X.astype(np.float16), y, date)
    Z = sp.transform_many(X, date)
    assert Z.shape == (len(y), 2)  # 3 classes -> 2 discriminant directions
    r = Regions("proto").fit(Z, y)
    assert (r.log_member(Z).argmax(1).cpu().numpy() == y).mean() > 0.95


def test_per_date_alignment_removes_offset():
    # same classes at both dates, recent date shifted by a constant: per-date standardisation undoes it
    X, y = blobs(d=16)
    X1 = X + 3.0
    Xa = np.concatenate([X, X1]).astype(np.float16)
    ya, date = np.r_[y, y], np.r_[np.zeros(len(y), int), np.ones(len(y), int)]
    shared = Space("raw", align="shared").fit(Xa, ya, date)
    per = Space("raw", align="per_date").fit(Xa, ya, date)
    gap = lambda sp: (sp.transform(X1, 1) - sp.transform(X, 0)).norm(dim=1).mean().item()
    assert gap(per) < 0.5 * gap(shared)


# ------------------------------------------------------------------ ranker, sample, calibration


class FakeStore:
    """PatchStore stand-in: n pairs x 2 dates x 1024 patches x d dims, three classes in blobs.
    About a quarter of the patches change class between the dates."""

    def __init__(self, n=12, d=8, seed=0):
        from change_retrieval.patches import CLASS_IDS

        rng = np.random.default_rng(seed)
        self.ids = [f"p{i}" for i in range(n)]
        cls = np.array([0, 3, 5])
        centres = rng.normal(scale=3.0, size=(3, d))
        self.before = cls[rng.integers(0, 3, (n, 1024))]
        self.after = self.before.copy()
        flip = rng.random((n, 1024)) < 0.25
        self.after[flip] = cls[rng.integers(0, 3, flip.sum())]
        self.changed = self.before != self.after
        cidx = lambda lab: np.searchsorted(cls, lab)
        self.emb = np.stack([
            centres[cidx(self.before)] + rng.normal(size=(n, 1024, d)),
            centres[cidx(self.after)] + 0.3 + rng.normal(size=(n, 1024, d)),  # small date offset
        ], 1).astype(np.float16)  # [n, 2, 1024, d]
        self.class_ids = [CLASS_IDS[c] for c in cls]


def _ranker(store, method="cluster_lda_proto", beta=1.5, k=5):
    from change_retrieval.clustering import ClusterFromTo, PatchSample

    class Index:
        ids = store.ids

    a, b = store.class_ids[0], store.class_ids[1]
    queries = [(a, b), (b, a), (a, store.class_ids[2])]
    sample = PatchSample(store, n_changed=100, n_other=50, cache=False)
    m = ClusterFromTo(queries, method, top_k=k, beta=beta, store=store, sample=sample)
    return m.fit(None, np.arange(8), Index())


def test_points_only_from_requested_pairs():
    from change_retrieval.clustering import PatchSample

    store = FakeStore()
    sample = PatchSample(store, n_changed=100, n_other=50, cache=False)
    pairs = np.array([2, 5, 7])
    X, y, date, jj = sample.points(pairs, max_points=10**6)
    rows, cols = sample.rows[jj], sample.cols[jj]
    assert set(np.unique(rows)) == set(pairs)  # leakage guard: nothing from other pairs
    # every returned point is the stored embedding and label of its (pair, patch, date)
    np.testing.assert_array_equal(X, store.emb[rows, date, cols])
    np.testing.assert_array_equal(y, np.where(date == 0, store.before[rows, cols], store.after[rows, cols]))
    # the class-capped subsample also stays inside the requested pairs
    _, _, _, jj2 = sample.points(pairs, max_points=300)
    assert len(jj2) <= 300 and set(np.unique(sample.rows[jj2])) <= set(pairs)


def test_cluster_scores_match_formula():
    store = FakeStore()
    m = _ranker(store, beta=1.5, k=5)
    i = 10  # a held-out pair
    z0 = m.space.transform(store.emb[i][0], 0)
    z1 = m.space.transform(store.emb[i][1], 1)
    lm0, lm1 = m.regions.log_member(z0), m.regions.log_member(z1)
    move = torch.log((z1 - z0).norm(dim=1).clamp(min=1e-3))
    expected = (lm0[:, m.a] + lm1[:, m.b] + 1.5 * move[:, None]).cpu().numpy()
    got = m.patch_scores(i).numpy()
    np.testing.assert_allclose(got, expected, rtol=1e-4, atol=1e-3)
    # pair score = mean of the top-k patch scores, per query
    top = -np.sort(-expected, axis=0)[:5].mean(0)
    np.testing.assert_allclose(m.score(None, [i])[0], top, rtol=1e-4, atol=1e-3)
    # beta and k are read at scoring time (no refit, cache stays valid)
    m.beta, m.k = 0.0, 1
    np.testing.assert_allclose(m.score(None, [i])[0], (lm0[:, m.a] + lm1[:, m.b]).max(0).values.cpu().numpy(), rtol=1e-4, atol=1e-3)


def test_changed_pairs_rank_first():
    # pair-level sanity: a pair with many a -> b patches outranks one with none
    store = FakeStore()
    a, b = 0, 3
    store.after[10] = store.before[10]
    store.before[11, :300], store.after[11, :300] = a, b
    cls = np.array([0, 3, 5])
    rng = np.random.default_rng(1)
    centres = store.emb[:8, 0].reshape(-1, 8)[store.before[:8].ravel() == a].mean(0), \
        store.emb[:8, 0].reshape(-1, 8)[store.before[:8].ravel() == b].mean(0)
    store.emb[11, 0, :300] = centres[0] + rng.normal(size=(300, 8))
    store.emb[11, 1, :300] = centres[1] + rng.normal(size=(300, 8))
    store.emb[10, 1] = store.emb[10, 0] + 0.1 * rng.normal(size=(1024, 8))
    m = _ranker(store, beta=1.0, k=8)
    S = m.score(None, [10, 11])
    assert S[1, 0] > S[0, 0]  # query 0 is a -> b


def test_temperature_is_the_label_nll_minimum():
    X, y = blobs(d=4)
    X = X / 3.0  # overlapping blobs, so the optimum T is interior
    Z = torch.as_tensor(X, device=DEVICE)
    r = Regions("proto").fit(Z, y)
    yt = torch.as_tensor(y, device=DEVICE)
    nll = lambda T: -float(r.log_member(Z, T)[torch.arange(len(y)), yt].mean())
    assert nll(r.T) <= nll(r.T * 1.5) + 1e-4 and nll(r.T) <= nll(r.T / 1.5) + 1e-4


def test_gmm_log_density_matches_scipy():
    from scipy.stats import multivariate_normal

    X, y = blobs(d=4)
    Z = torch.as_tensor(X, device=DEVICE)
    r = Regions("gmm", n_components=3).fit(Z, y)
    E = r.energy(Z).cpu().numpy()
    w = r.logprior.exp().cpu().numpy()
    dens = []
    for k in range(3):
        L = r.L[k].cpu().numpy().astype(np.float64)
        cov = np.linalg.inv(L @ L.T)  # precision = L L^T
        dens.append(multivariate_normal(r.mean[k].cpu().numpy(), cov).logpdf(X))
    dens = np.stack(dens, 1)
    np.testing.assert_allclose(E, dens, rtol=1e-3, atol=1e-2)
    np.testing.assert_allclose(w.sum(), 1.0, atol=1e-5)
    # at T = 1 the component posterior is the usual GMM responsibility
    post = r.log_component(Z, 1.0).cpu().numpy()
    ref = dens + np.log(w)
    ref = ref - np.logaddexp.reduce(ref, axis=1, keepdims=True)
    np.testing.assert_allclose(post, ref, atol=1e-2)


def test_multiproto_prior_is_per_class_and_untempered():
    rng = np.random.default_rng(0)
    # class 0 big and spread (several centroids), class 3 small (one centroid)
    X = np.concatenate([rng.normal(scale=3.0, size=(5000, 4)), 6 + rng.normal(size=(100, 4))]).astype(np.float32)
    y = np.r_[np.zeros(5000, int), np.full(100, 3)]
    Z = torch.as_tensor(X, device=DEVICE)
    r = Regions("multiproto").fit(Z, y)
    owner = r.logmap.argmax(1).cpu().numpy()
    assert (owner == 0).sum() > 1 and (owner == 3).sum() == 1
    for c in (0, 3):  # every class has total prior 1
        assert abs(torch.logsumexp(r.logprior[torch.as_tensor(owner == c)], 0).item()) < 1e-5
    # with a huge temperature distances stop mattering: membership -> the class prior (1/2 each),
    # not the share of centroids (which it was when the prior sat inside the temperature)
    m = r.log_member(Z[:50], T=1e9).exp()
    np.testing.assert_allclose(m[:, 0].cpu().numpy(), 0.5, atol=1e-3)
    np.testing.assert_allclose(m[:, 3].cpu().numpy(), 0.5, atol=1e-3)
