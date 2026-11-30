"""Data for the "shared space" figure: where patches sit, and how changed patches move.

Fits cluster_lda_proto on the training folds of fold 0, then, for held-out pairs:
  - a 2D view of the LDA space: the 2 discriminant directions separating three chosen classes
    (a 3-class LDA on the shared-space coordinates), so their regions are as visible as possible
  - background points: held-out patches of both dates, labelled by class
  - prototypes of all classes
  - moves: changed patches whose label goes between two of the three classes (2015 -> recent),
    and as many unchanged patches of the same classes, for contrast

Writes outputs/cluster_space.json (consumed by the explanation page).

Usage: uv run python scripts/cluster_space_figure.py
"""

from __future__ import annotations

import json

import numpy as np
import torch
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from change_retrieval.clustering import ClusterFromTo, PatchSample
from change_retrieval.data import CLASSES, ROOT, PairIndex
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups
from change_retrieval.patches import CLASS_IDS, COL, PatchStore

SHOW = [10, 1, 7]  # herbaceous vegetation, building, deciduous
N_BG, N_MOVE = 1500, 60


def main():
    rng = np.random.default_rng(0)
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    tr, te = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)[0]
    store = PatchStore()
    m = ClusterFromTo(queries, "cluster_lda_proto", store=store, sample=PatchSample(store)).fit(None, tr, index)
    show = [COL[c] for c in SHOW]

    Z0, Z1, yb, ya, ch = [], [], [], [], []
    with torch.no_grad():
        for i in te:
            z0, z1 = m.embed_pair(int(i))
            Z0.append(z0.cpu().numpy()); Z1.append(z1.cpu().numpy())
            yb.append(store.before[i]); ya.append(store.after[i]); ch.append(store.changed[i])
    Z0, Z1, yb, ya, ch = map(np.concatenate, (Z0, Z1, yb, ya, ch))

    # 2D view: 3-class LDA on the shared-space coordinates of the shown classes (both dates)
    Zall, yall = np.concatenate([Z0, Z1]), np.concatenate([yb, ya])
    sel = np.isin(yall, show)
    view = LinearDiscriminantAnalysis(n_components=2).fit(Zall[sel], yall[sel])
    P = lambda Z: view.transform(Z)

    bg = rng.choice(np.flatnonzero(sel), N_BG, replace=False)
    bg2 = P(Zall[bg])
    C = m.regions.C.cpu().numpy()
    present = [CLASS_IDS[int(k)] for k in m.regions.logmap.argmax(1).cpu().numpy()]
    protos = P(C)

    moved = np.flatnonzero(ch & np.isin(yb, show) & np.isin(ya, show) & (yb != ya))
    still = np.flatnonzero(~ch & np.isin(yb, show) & (yb == ya))
    moved = rng.choice(moved, min(N_MOVE, len(moved)), replace=False)
    still = rng.choice(still, len(moved), replace=False)
    lm0 = m.regions.log_member(torch.as_tensor(Z0[np.r_[moved, still]])).argmax(1).numpy()
    lm1 = m.regions.log_member(torch.as_tensor(Z1[np.r_[moved, still]])).argmax(1).numpy()

    def arrows(idx, off):
        a, b = P(Z0[idx]), P(Z1[idx])
        return [{"x0": float(a[j, 0]), "y0": float(a[j, 1]), "x1": float(b[j, 0]), "y1": float(b[j, 1]),
                 "before": CLASSES[CLASS_IDS[yb[i]]], "after": CLASSES[CLASS_IDS[ya[i]]],
                 "pred_before": CLASSES[CLASS_IDS[lm0[off + j]]], "pred_after": CLASSES[CLASS_IDS[lm1[off + j]]],
                 "dist": float(np.linalg.norm(Z1[i] - Z0[i]))} for j, i in enumerate(idx)]

    out = {
        "classes": [CLASSES[c] for c in SHOW],
        "points": [{"x": float(x), "y": float(y), "cls": CLASSES[CLASS_IDS[yall[i]]], "date": "2015" if i < len(Z0) else "recent"}
                   for (x, y), i in zip(bg2, bg)],
        "prototypes": [{"x": float(x), "y": float(y), "cls": CLASSES[c], "shown": c in SHOW} for (x, y), c in zip(protos, present)],
        "moved": arrows(moved, 0),
        "still": arrows(still, len(moved)),
        "median_dist_moved": float(np.median([np.linalg.norm(Z1[i] - Z0[i]) for i in moved])),
        "median_dist_still": float(np.median([np.linalg.norm(Z1[i] - Z0[i]) for i in still])),
    }
    (ROOT / "outputs" / "cluster_space.json").write_text(json.dumps(out))
    print(f"saved outputs/cluster_space.json: {len(out['moved'])} moved, {len(out['still'])} still; "
          f"median move {out['median_dist_moved']:.2f} vs {out['median_dist_still']:.2f}")


if __name__ == "__main__":
    main()
