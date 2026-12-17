"""Qualitative retrieval figures for the patch-level from/to model

Fits the dense patch model on each spatial training fold (with the hyper-parameters chosen by
run_cv.py for that fold, read from its json), scores the held-out fold, and so gets an
out-of-fold score for every (pair, query). For a few queries it then draws the top-ranked pairs:
2015 photo, recent photo, the model's patch scores for the query, and the true pixels of the
transition.

Queries are picked by a fixed rule, not by results: the most frequent transition of each
frequency bucket (common, medium, rare), plus any given with --query "a,b".

Usage: uv run python -u scripts/exploration/qualitative.py [--cv outputs/cv_....json] [--top 5]
Writes outputs/oof_patch_from_to.npz and outputs/figures/top<k>_<query>.png
"""

from __future__ import annotations

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from change_retrieval.data import CLASSES, ROOT, PairIndex, load_images, load_label_mask, transition_name
from change_retrieval.evaluation import load_coords, query_buckets, spatial_folds, spatial_groups
from change_retrieval.metrics import average_precision
from change_retrieval.patches import GRID, PatchFromTo, PatchStore

OUT = ROOT / "outputs"


def latest_cv_with(method: str):
    for p in sorted(OUT.glob("cv_*.json"), reverse=True):
        d = json.loads(p.read_text())
        if method in d["chosen_params"]:
            return p
    raise FileNotFoundError(f"no cv json with {method}: run scripts/run_cv.py --methods {method}")


def short(c: int) -> str:
    return CLASSES[c].replace(" vegetation", "").replace(" surface", "").replace("swimming_pool", "pool")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", default=None)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--query", action="append", default=[], help='extra query "before_id,after_id"')
    args = ap.parse_args()

    cv_path = args.cv or latest_cv_with("patch_from_to")
    cv = json.loads(open(cv_path).read())
    a = cv["args"]
    params = cv["chosen_params"]["patch_from_to"]
    print(f"params per fold from {cv_path}: {params}", flush=True)

    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= a["min_total"]]
    Y = index.relevance(queries)
    folds = spatial_folds(spatial_groups(load_coords(index.ids), a["link_m"]), a["folds"], a["seed"])
    store = PatchStore()

    S = np.full(Y.shape, np.nan)
    fold_of = np.zeros(len(index.ids), int)
    models = []
    for f, (tr, te) in enumerate(folds):
        t = time.time()
        m = PatchFromTo(queries, params[f]["wd"], top_k=params[f]["k"], store=store).fit(None, tr, index)
        S[te] = m.score(None, te)
        fold_of[te] = f
        models.append(m)
        print(f"  fold {f + 1}/{len(folds)} fitted and scored in {time.time() - t:.0f} s", flush=True)
    np.savez(OUT / "oof_patch_from_to.npz", ids=np.array(index.ids), queries=np.array(queries), scores=S, fold=fold_of)

    buckets = query_buckets(Y, queries)
    counts = Y.sum(0)
    picks = [int(np.flatnonzero(buckets[b])[np.argmax(counts[buckets[b]])]) for b in ["common", "medium", "rare"]]
    for s in args.query:
        picks.append(queries.index(tuple(int(x) for x in s.split(","))))

    figdir = OUT / "figures"
    figdir.mkdir(exist_ok=True)
    for qi in picks:
        q = queries[qi]
        order = np.argsort(-S[:, qi], kind="stable")[: args.top]
        ap_q = average_precision(S[:, qi], Y[:, qi])
        hits = int(Y[order, qi].sum())
        print(f"{transition_name(q)}: {counts[qi]} positive pairs, out-of-fold AP {ap_q:.3f}, {hits}/{args.top} correct in top {args.top}", flush=True)

        fig, axes = plt.subplots(args.top, 4, figsize=(11, 2.9 * args.top), constrained_layout=True)
        for c, title in enumerate(["2015", "recent", "model: patch score", f"truth: {short(q[0])} -> {short(q[1])}"]):
            axes[0, c].set_title(title, fontsize=11)
        for r, i in enumerate(order):
            pid = index.ids[i]
            img15, img = load_images(pid)
            lbl = load_label_mask(pid)
            ps = models[fold_of[i]].patch_scores(int(i))[:, qi].float().cpu().numpy().reshape(GRID, GRID)
            truth = (lbl[..., 0] > 0) & (lbl[..., 2] == q[0]) & (lbl[..., 1] == q[1])
            axes[r, 0].imshow(img15[..., :3])
            axes[r, 1].imshow(img[..., :3])
            axes[r, 2].imshow(img[..., :3])
            axes[r, 2].imshow(np.exp(ps), cmap="magma", alpha=0.6, extent=(0, 512, 512, 0), interpolation="nearest")
            axes[r, 3].imshow(img[..., :3], alpha=0.35)
            axes[r, 3].imshow(np.ma.masked_where(~truth, truth), cmap="autumn", alpha=0.9, interpolation="nearest")
            ok = bool(Y[i, qi])
            others = ", ".join(f"{short(x)}->{short(y)}" for x, y in index.transitions[i]) or "no listed change"
            axes[r, 0].set_ylabel(f"#{r + 1} {'correct' if ok else 'wrong'}\n{pid}", fontsize=10, color="#1a7f37" if ok else "#c62828")
            axes[r, 3].set_xlabel(others if len(others) < 60 else others[:57] + "...", fontsize=8)
            for ax in axes[r]:
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_color("#1a7f37" if ok else "#c62828"), sp.set_linewidth(2.5)
        fig.suptitle(f"Query {transition_name(q)}  |  {counts[qi]} pairs contain it  |  "
                     f"{hits}/{args.top} correct in top {args.top}, AP {ap_q:.2f} (out-of-fold)", fontsize=12)
        name = f"top{args.top}_{short(q[0])}_to_{short(q[1])}".replace(" ", "_")
        fig.savefig(figdir / f"{name}.png", dpi=80)
        plt.close(fig)
        print(f"  wrote outputs/figures/{name}.png", flush=True)


if __name__ == "__main__":
    main()
