"""Turn a pair of dense embeddings [C, H, W] into compact pair descriptors."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def patch_change_map(e1: torch.Tensor, e2: torch.Tensor) -> torch.Tensor:
    """Cosine distance between the two dates for every patch: [H, W] in [0, 2]."""
    return 1 - F.cosine_similarity(e1, e2, dim=0)


def pair_descriptor(e1: torch.Tensor, e2: torch.Tensor, temperature: float = 0.1) -> dict[str, torch.Tensor]:
    """Pooled descriptors of a pair, kept separate so methods can pick what they need.

    - mean1 / mean2: global average of each date's patches [C]
    - chg1 / chg2:   average weighted towards patches that changed most [C]
                     (softmax over the patch change map), i.e. "what was there"
                     and "what is there now" where something happened
    - change_stats:  [mean, max, p90] of the patch change map
    """
    c = e1.shape[0]
    chg = patch_change_map(e1, e2)
    w = torch.softmax(chg.flatten() / temperature, dim=0)
    f1, f2 = e1.reshape(c, -1), e2.reshape(c, -1)
    flat = chg.flatten()
    return {
        "mean1": f1.mean(1),
        "mean2": f2.mean(1),
        "chg1": f1 @ w,
        "chg2": f2 @ w,
        "change_stats": torch.stack([flat.mean(), flat.max(), flat.quantile(0.9)]),
    }
