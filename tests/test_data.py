import numpy as np
import torch

from change_retrieval.data import parse_transitions, patch_change_fraction, transitions_from_mask
from change_retrieval.features import pair_descriptor


def test_parse_transitions_dedups_and_skips_blank_lines():
    text = (
        '{"cat1_id": 10, "cat2_id": 3, "cat1_name": "herbaceous vegetation", "cat2_name": "impervious surface"}\n'
        "\n"
        '{"cat1_id": 2, "cat2_id": 7, "cat1_name": "pervious surface", "cat2_name": "deciduous"}\n'
        '{"cat1_id": 10, "cat2_id": 3, "cat1_name": "herbaceous vegetation", "cat2_name": "impervious surface"}\n'
    )
    # stored in temporal order (before, after) = (cat2, cat1)
    assert parse_transitions(text) == [(3, 10), (7, 2)]
    assert parse_transitions("") == []


def _mask():
    lbl = np.zeros((64, 64, 3), dtype=np.uint8)
    lbl[..., 1] = lbl[..., 2] = 10  # herbaceous at both dates (ch1 = recent, ch2 = 2015)
    lbl[:32, :, 0] = 255  # top half changed...
    lbl[:32, :, 1] = 1  # ...and is building now (1024 px)
    lbl[40:42, :2, 0] = 255  # tiny change of 4 px to water
    lbl[40:42, :2, 1] = 5
    return lbl


def test_transitions_from_mask_threshold():
    assert transitions_from_mask(_mask(), min_pixels=1) == [(10, 1), (10, 5)]
    assert transitions_from_mask(_mask(), min_pixels=100) == [(10, 1)]


def test_patch_change_fraction():
    f = patch_change_fraction(_mask(), grid=2)
    assert f.shape == (2, 2) and f[0, 0] == 1.0 and f[1, 0] < 0.01


def test_pair_descriptor_shapes():
    e1, e2 = torch.randn(16, 4, 4), torch.randn(16, 4, 4)
    d = pair_descriptor(e1, e2)
    assert d["chg1"].shape == (16,) and d["change_stats"].shape == (3,)
    assert torch.allclose(pair_descriptor(e1, e1)["change_stats"], torch.zeros(3), atol=1e-5)
