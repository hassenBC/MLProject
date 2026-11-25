import numpy as np
import torch

from change_retrieval.index import MISSING, TransitionIndex
from change_retrieval.metrics import average_precision, average_precision_listed


def _logp(rng, n_patches, c):
    return torch.log_softmax(torch.as_tensor(rng.normal(size=(n_patches, c)) * 2, dtype=torch.float32), 1)


def _pairs(seed, n=6, p=20, c=5):
    rng = np.random.default_rng(seed)
    return {r: (_logp(rng, p, c), _logp(rng, p, c)) for r in range(n)}


def _build(pairs, c, **kw):
    idx = TransitionIndex(c, **kw)
    for r, (lb, la) in pairs.items():
        idx.add(r, lb, la)
    return idx.finalize()


def _exact(lb, la, a, b, k):
    return (lb[:, a] + la[:, b]).topk(k).values.mean().item()


def test_exact_index_equals_topk_mean_of_patch_scores():
    c, k = 5, 3
    pairs = _pairs(0, c=c)
    idx = _build(pairs, c, k=k)
    for a in range(c):
        for b in range(c):
            rows, scores = idx.query(a, b)
            if a == b:
                assert len(rows) == 0  # no-change clusters are never stored
                continue
            assert len(rows) == len(pairs) and np.all(np.diff(scores) <= 0)  # every pair, sorted
            for r, s in zip(rows, scores):
                assert abs(s - _exact(*pairs[int(r)], a, b, k)) < 1e-5


def test_pruning_changes_membership_not_scores():
    c, k = 5, 3
    pairs = _pairs(1, c=c)
    for diag in (False, True):
        idx = _build(pairs, c, k=k, top_m=1, diag_competes=diag)
        for (a, b), (rows, scores) in idx.lists.items():
            assert a != b
            for r, s in zip(rows, scores):
                assert abs(s - _exact(*pairs[int(r)], a, b, k)) < 1e-5
            lb, la = pairs[int(rows[0])]
            vote = (lb[:, :, None] + la[:, None, :]).reshape(len(lb), c * c)
            if not diag:
                vote[:, torch.eye(c, dtype=torch.bool).reshape(-1)] = float("-inf")
            assert (vote.argmax(1) == a * c + b).any()  # listed pair has a patch voting for (a, b)


def test_diag_vote_drops_unchanged_patches():
    c = 3
    lb = torch.log(torch.tensor([[0.98, 0.01, 0.01]] * 4))
    la = torch.log(torch.tensor([[0.98, 0.01, 0.01]] * 4))  # every patch: surely 0 -> 0
    idx = _build({0: (lb, la)}, c, k=2, top_m=1, diag_competes=True)
    assert idx.n_entries() == 0
    idx = _build({0: (lb, la)}, c, k=2, top_m=1, diag_competes=False)
    assert idx.n_entries() > 0  # without the diagonal vote the unchanged patches are forced into a list


def test_score_matrix_marks_absent_pairs():
    c = 3
    idx = _build(_pairs(2, n=4, p=5, c=c), c, k=2, top_m=1)
    S = idx.score_matrix(np.arange(4), [(0, 1), (2, 0)])
    for q, (a, b) in enumerate([(0, 1), (2, 0)]):
        rows, _ = idx.query(a, b)
        assert set(np.flatnonzero(S[:, q] > MISSING)) == set(rows.tolist())


def test_ap_listed_counts_unlisted_relevant_as_missed():
    scores = np.array([3.0, 2.0, 1.0, 0.0])
    rel = np.array([True, False, True, True])
    assert abs(average_precision_listed(scores, rel, np.ones(4, bool)) - average_precision(scores, rel)) < 1e-12
    # only the first two listed: one relevant found at rank 1 out of three relevant
    assert abs(average_precision_listed(scores, rel, np.array([True, True, False, False])) - 1 / 3) < 1e-12
    assert average_precision_listed(scores, rel, np.zeros(4, bool)) == 0.0
