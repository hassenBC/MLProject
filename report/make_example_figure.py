"""Fig. 2: patch probabilities on one held-out pair.

Usage: uv run python report/make_example_figure.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402

from change_retrieval.data import ROOT, PairIndex, load_images, load_label_mask  # noqa: E402
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups  # noqa: E402
from change_retrieval.patches import COL, GRID, PatchFromTo, PatchStore  # noqa: E402

INDEX = ROOT / "outputs" / "index_20261213_164332_cv5_move.json"
OUT = Path(__file__).resolve().parent / "figures" / "fig_example.png"
PAIR_ID, QUERY = "038279", (10, 2)  # herbaceous vegetation -> pervious surface


def main():
    res = json.loads(INDEX.read_text())
    a = res["args"]
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= a["min_total"]]
    folds = spatial_folds(spatial_groups(load_coords(index.ids), a["link_m"]), a["folds"], a["seed"])
    i = index.ids.index(PAIR_ID)
    f = next(k for k, (_, te) in enumerate(folds) if i in te)
    p = res["chosen_params"][res["folds_run"].index(f)]
    m = PatchFromTo(queries, p["wd"], top_k=p["k"], store=PatchStore()).fit(None, folds[f][0], index)
    with torch.no_grad():
        e = torch.as_tensor(m.store.pair(i), device=m.a.device)
        pb = m.before.log_proba(e[0])[:, COL[QUERY[0]]].exp().cpu().numpy().reshape(GRID, GRID)
        pa = m.after.log_proba(e[1])[:, COL[QUERY[1]]].exp().cpu().numpy().reshape(GRID, GRID)

    img15, img = load_images(PAIR_ID)
    lbl = load_label_mask(PAIR_ID)
    truth = (lbl[..., 0] > 0) & (lbl[..., 2] == QUERY[0]) & (lbl[..., 1] == QUERY[1])

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 7.5, "mathtext.fontset": "stix"})
    fig, axes = plt.subplots(1, 5, figsize=(3.45, 0.95))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.80, bottom=0.01, wspace=0.05)
    panels = [("(a) 2015", img15[..., :3], None), ("(b) Recent", img[..., :3], None),
              ("(c) $p_B$(herb.)", img15[..., :3], pb), ("(d) $p_A$(perv.)", img[..., :3], pa),
              ("(e) Product", img[..., :3], pb * pa)]
    for k, (ax, (title, base, heat)) in enumerate(zip(axes, panels)):
        ax.imshow(base, alpha=1 if heat is None else 0.5)
        if heat is not None:
            ax.imshow(heat, cmap="magma", alpha=0.75, extent=(0, 512, 512, 0), interpolation="nearest",
                      vmin=0, vmax=heat.max())
        if k == 4:
            ax.contour(truth, levels=[0.5], colors=["#1baf7a"], linewidths=0.8)
        ax.set_title(title, fontsize=7.5, pad=1.5)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.4)
    fig.savefig(OUT, dpi=400, bbox_inches="tight", pad_inches=0.01)
    print("saved", OUT)


if __name__ == "__main__":
    main()
