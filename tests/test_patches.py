import numpy as np
import torch

from change_retrieval.patches import LinearHead, patch_labels


def test_patch_labels_order_and_majority():
    lbl = np.zeros((64, 64, 3), np.uint8)
    lbl[..., 1] = 10  # recent: herbaceous
    lbl[..., 2] = 7  # 2015: deciduous
    lbl[:32, 32:, 1] = 1  # top-right quadrant is building now...
    lbl[:32, 32:, 0] = 255  # ...and changed
    lbl[:32, 32:40, 1] = 5  # minority water strip inside that quadrant
    before, after, change = patch_labels(lbl, grid=2)
    # row-major: patch 1 = (y=0, x=1) = top-right
    assert list(before) == [7, 7, 7, 7]
    assert list(after) == [10, 1, 10, 10]
    assert list(change) == [0, 1, 0, 0]


def test_patch_order_matches_embedding_reshape():
    # embedding [C, H, W] -> [H*W, C] must index patch (y, x) at y * W + x, like patch_labels
    emb = torch.arange(2 * 2 * 3).reshape(2, 2, 3)  # C=2, H=2, W=3
    flat = emb.reshape(2, -1).T
    assert torch.equal(flat[1 * 3 + 2], emb[:, 1, 2])


def test_linear_head_learns_separable_classes():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, 8)).astype(np.float16)
    y = (X[:, 0] > 0).astype(np.int64) + 2 * (X[:, 1] > 0)
    head = LinearHead("ce", weight_decay=1e-4, chunk=128).fit(X, y, n_out=4)
    acc = (head.log_proba(X).argmax(1).cpu().numpy() == y).mean()
    assert acc > 0.95
