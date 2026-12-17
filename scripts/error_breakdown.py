"""Classes shared with the query by the wrong pairs in the top 10, and by a random wrong pair

Usage: uv run python scripts/error_breakdown.py outputs/index_<...>_cv5_move.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cv import build  # noqa: E402

from change_retrieval.data import PROCESSED, ROOT, PairIndex  # noqa: E402
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups  # noqa: E402

GROUPS = ["before only", "after only", "both", "neither"]


def group_of(has_a, has_b):
    return np.where(has_a & has_b, 2, np.where(has_a, 0, np.where(has_b, 1, 3)))


def main():
    res = json.loads(Path(sys.argv[1]).read_text())
    torch.set_num_threads(16)
    index = PairIndex.load()
    feats = dict(np.load(PROCESSED / "features.npz"))
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= res["args"]["min_total"]]
    Y = index.relevance(queries)
    groups = spatial_groups(load_coords(index.ids), res["args"]["link_m"])
    folds = spatial_folds(groups, res["args"]["folds"], res["args"]["seed"])
    top, rnd = np.zeros(4), np.zeros(4)
    for f, p in zip(res["folds_run"], res["chosen_params"]):
        tr, te = folds[f]
        model = build(res["args"]["method"], queries, p).fit(feats, tr, index)
        S = np.asarray(model.score(feats, te))
        for j, (a, b) in enumerate(queries):
            rel = Y[te, j]
            if not rel.any():
                continue
            has_a = np.array([any(t[0] == a for t in index.transitions[i]) for i in te])
            has_b = np.array([any(t[1] == b for t in index.transitions[i]) for i in te])
            g = group_of(has_a, has_b)
            wrong = [r for r in np.argsort(-S[:, j])[:10] if not rel[r]]
            top += np.bincount(g[wrong], minlength=4)
            rnd += np.bincount(g[~rel], minlength=4) / max((~rel).sum(), 1)
        print(f"fold {f} done", flush=True)
    top, rnd = top / top.sum(), rnd / rnd.sum()
    out = {"source": sys.argv[1], "groups": GROUPS, "top10_wrong": top.tolist(), "random_wrong": rnd.tolist()}
    for n, v in [("top10 wrong", top), ("random wrong", rnd)]:
        print(n, {g: round(100 * x, 1) for g, x in zip(GROUPS, v)}, "shares a class:", round(100 * (1 - v[3]), 1))
    (ROOT / "outputs" / "error_breakdown_move.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
