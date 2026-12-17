"""Static figures for the README, written to figures/ (versioned)

Reads the latest CV json that contains the patch methods and outputs/oof_patch_from_to.npz
(written by scripts/exploration/qualitative.py). The "how it works" figure refits the dense patch model on
the training folds of one pair (about 20 s on GPU).

Usage: uv run python -u scripts/exploration/make_figures.py
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from change_retrieval.data import ROOT, PairIndex, load_images, load_label_mask, transition_name
from change_retrieval.evaluation import load_coords, query_buckets, spatial_folds, spatial_groups
from change_retrieval.patches import COL, GRID, PatchFromTo, PatchStore

OUT = ROOT / "figures"
INK, MUTED, GRIDC, MUTE = "#16231f", "#56655f", "#e3e8e5", "#c9d1cd"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#c3c2b7"
RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # ordinal: method ladder, first step faintest

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRIDC, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 12, "axes.titlelocation": "left",
    "figure.dpi": 110, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def latest_cv():
    for p in sorted((ROOT / "outputs").glob("cv_*.json"), reverse=True):
        d = json.loads(p.read_text())
        if "patch_mil" in d["summary"]:
            return d
    raise FileNotFoundError("run scripts/run_cv.py with patch_from_to and patch_mil first")


def ladder(cv):
    s = cv["summary"]
    rows = [("Random", s["random"]), ("One classifier per change", s["per_transition_probe"]),
            ("From / to, pair level", s["factorized_from_to"]),
            ("From / to, patch level\n(pair labels only)", s["patch_mil"]),
            ("From / to, patch level\n(per-pixel labels)", s["patch_from_to"])]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, (name, r) in enumerate(rows):
        m, sd = r["all"]["AP"]
        ax.barh(i, m, height=0.55, color=BLUE if "patch" in name else MUTE)
        ax.text(m + 0.006, i, f"{m:.3f}", va="center", fontsize=10, color=INK)
    chance = s["random"]["all"]["chance_AP"][0]
    ax.axvline(chance, color=INK, lw=1, alpha=0.6)
    ax.text(chance + 0.004, len(rows) - 0.45, "chance", fontsize=9, color=MUTED)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("mAP (117 queries, 5 spatial folds; higher is better)")
    ax.grid(axis="x", color=GRIDC, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Each idea adds to the last")
    fig.savefig(OUT / "results_ladder.png")
    plt.close(fig)


def buckets(cv):
    s = cv["summary"]
    series = [("One classifier per change", "per_transition_probe"), ("From / to, pair level", "factorized_from_to"),
              ("Patch level, pair labels", "patch_mil"), ("Patch level, per-pixel labels", "patch_from_to")]
    groups = [("common", "Common\n(30+ pairs)"), ("medium", "Medium\n(10-29)"), ("rare", "Rare\n(3-9)")]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    w = 0.19
    for si, (name, key) in enumerate(series):
        vals = [s[key][g]["AP"][0] for g, _ in groups]
        xs = np.arange(len(groups)) + (si - 1.5) * (w + 0.01)
        ax.bar(xs, vals, width=w, color=RAMP[si], label=name)
        if si in (1, 3):
            for x, v in zip(xs, vals):
                ax.text(x, v + 0.008, f"{v:.2f}", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(range(len(groups)), [g[1] for g in groups])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.52)
    ax.set_ylabel("mAP")
    ax.grid(axis="y", color=GRIDC, lw=1)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    ax.set_title("The gain is largest on rare changes")
    fig.savefig(OUT / "results_by_frequency.png")
    plt.close(fig)


def scatter(cv):
    pq = cv["per_query_AP_mean_over_folds"]
    a, b = np.array(pq["factorized_from_to"], float), np.array(pq["patch_from_to"], float)
    fig, ax = plt.subplots(figsize=(4.4, 4.4))
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1)
    ax.scatter(a, b, s=26, color=BLUE, edgecolor="white", linewidth=1, zorder=3)
    ax.text(0.03, 0.95, f"{(b > a).sum()} queries improved", fontsize=10, color=INK, va="top")
    ax.text(0.97, 0.04, f"{(b < a).sum()} got worse", fontsize=10, color=INK, ha="right")
    ax.set_xlim(0, 1.02), ax.set_ylim(0, 1.02)
    ax.set_xlabel("AP, pair-level from/to")
    ax.set_ylabel("AP, patch level")
    ax.grid(color=GRIDC, lw=1)
    ax.set_axisbelow(True)
    ax.set_title("One dot per query")
    fig.savefig(OUT / "per_query.png")
    plt.close(fig)


def near_misses():
    d = np.load(ROOT / "outputs" / "oof_patch_from_to.npz")
    S, Q = d["scores"], [tuple(q) for q in d["queries"]]
    index = PairIndex.load()
    Y = index.relevance(Q)

    def kind(ts, q):
        bb, aa = any(t[0] == q[0] for t in ts), any(t[1] == q[1] for t in ts)
        return "both" if bb and aa else "before" if bb else "after" if aa else "neither"

    keys = ["before", "after", "both", "neither"]
    model, rand = dict.fromkeys(keys, 0.0), dict.fromkeys(keys, 0.0)
    for j, q in enumerate(Q):
        for i in np.argsort(-S[:, j])[:10]:
            if not Y[i, j]:
                model[kind(index.transitions[i], q)] += 1
        neg = np.flatnonzero(~Y[:, j])
        for i in neg:
            rand[kind(index.transitions[i], q)] += 1 / len(neg)
    labels = {"before": "right 'before' class", "after": "right 'after' class", "both": "both right, different spots", "neither": "neither"}
    colors = {"before": BLUE, "after": ORANGE, "both": AQUA, "neither": GRAY}
    fig, ax = plt.subplots(figsize=(7.2, 1.9))
    for row, (name, c) in enumerate([("wrong pairs in\nthe model's top 10", model), ("a random\nwrong pair", rand)]):
        tot, x = sum(c.values()), 0.0
        for k in keys:
            v = c[k] / tot
            ax.barh(row, v - 0.004, left=x, height=0.6, color=colors[k], label=labels[k] if row == 0 else None)
            if v > 0.06:
                ax.text(x + 0.012, row, f"{v:.0%}", va="center", fontsize=9.5, color="white" if k in ("before", "after") else INK)
            x += v
    ax.set_yticks([0, 1], ["wrong pairs in\nthe model's top 10", "a random\nwrong pair"])
    ax.invert_yaxis()
    ax.set_xlim(0, 1), ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(frameon=False, fontsize=9, ncol=4, loc="upper center", bbox_to_anchor=(0.45, -0.02), handlelength=1)
    ax.set_title("Wrong answers are mostly near misses")
    fig.savefig(OUT / "near_misses.png")
    plt.close(fig)


def how_it_works(cv, pair_id="038279", query=(10, 2)):
    """One real pair: P(was a) per patch, P(is b) per patch, and their same-patch combination"""
    index = PairIndex.load()
    a = cv["args"]
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= a["min_total"]]
    folds = spatial_folds(spatial_groups(load_coords(index.ids), a["link_m"]), a["folds"], a["seed"])
    i = index.ids.index(pair_id)
    f = next(k for k, (_, te) in enumerate(folds) if i in te)
    p = cv["chosen_params"]["patch_from_to"][f]
    m = PatchFromTo(queries, p["wd"], top_k=p["k"], store=PatchStore()).fit(None, folds[f][0], index)
    import torch

    with torch.no_grad():
        e = torch.as_tensor(m.store.pair(i), device=m.a.device)
        pb = m.before.log_proba(e[0])[:, COL[query[0]]].exp().cpu().numpy().reshape(GRID, GRID)
        pa = m.after.log_proba(e[1])[:, COL[query[1]]].exp().cpu().numpy().reshape(GRID, GRID)
    img15, img = load_images(pair_id)
    lbl = load_label_mask(pair_id)
    truth = (lbl[..., 0] > 0) & (lbl[..., 2] == query[0]) & (lbl[..., 1] == query[1])

    fig, axes = plt.subplots(1, 5, figsize=(13, 3.1), constrained_layout=True)
    panels = [("2015 photo", img15[..., :3], None), ("recent photo", img[..., :3], None),
              ("P(was herbaceous)\nasked of the 2015 patch", img15[..., :3], pb),
              ("P(is pervious)\nasked of the recent patch", img[..., :3], pa),
              ("both on the same patch\n= the pair's score", img[..., :3], pb * pa)]
    for ax, (title, base, heat) in zip(axes, panels):
        ax.imshow(base, alpha=1 if heat is None else 0.55)
        if heat is not None:
            ax.imshow(heat, cmap="magma", alpha=0.75, extent=(0, 512, 512, 0), interpolation="nearest", vmin=0, vmax=heat.max())
        ax.set_title(title, fontsize=10, fontweight="normal", loc="center")
        ax.set_xticks([]), ax.set_yticks([])
    axes[-1].contour(truth, levels=[0.5], colors=[AQUA], linewidths=1.5)
    fig.suptitle(f"Query: {transition_name(query)}   (green outline = true change, never shown to the model at test time)",
                 fontsize=11, x=0.01, ha="left")
    fig.savefig(OUT / "how_it_works.png", dpi=90)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    cv = latest_cv()
    for fn in (ladder, buckets, scatter):
        fn(cv)
        print(f"  {fn.__name__} done", flush=True)
    near_misses()
    print("  near_misses done", flush=True)
    how_it_works(cv)
    print("  how_it_works done", flush=True)


if __name__ == "__main__":
    main()
