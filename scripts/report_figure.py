"""Figures of the report (report/figures/).

  uv run python scripts/report_figure.py              # tradeoff, near_misses, scaling, topm, ladder (.pdf)
  uv run python scripts/report_figure.py --pipeline   # pipeline.pdf: the patch model on one held-out pair
                                                      #   (fits the heads: run on a GPU node)

tradeoff: mAP = 5 spatial folds (README Table 4); query time = one job on one V100
(scripts/speed_all.py, its cuda output), fold 1, 200 pairs, mean over 20 queries of the median
run; index lookups are the mean of 20,000 back-to-back calls.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
BLUE, ORANGE, GREY, AQUA = "#257de0", "#f47230", "#6b6b6b", "#00b894"

# (label, speed_all key, mAP, family, label dx (points), label dy, ha)
POINTS = [
    ("", "clustering scan, nothing stored", 0.440, "c", 0, 0, "center"),
    ("", "clustering scan + motion filter, nothing stored", 0.440, "c", 0, 0, "center"),
    ("", "clustering scan, terms cached", 0.440, "c", 0, 8, "center"),
    ("D: cells + rerank", "D: hard cells 1024 + clustering rerank, nothing cached", 0.417, "c", 0, -9, "center"),
    ("D, terms stored", "D: hard cells 1024 + clustering rerank, terms cached", 0.417, "c", 0, -9, "center"),
    ("A: hard cells", "hard cells 512", 0.373, "c", 6, 0, "left"),
    ("soft-region index", "soft regions, F=10", 0.428, "c", 6, -2, "left"),
    ("", "baseline scan, nothing stored", 0.439, "b", 0, 0, "center"),
    ("", "baseline scan + motion filter, nothing stored", 0.443, "b", 0, 0, "center"),
    ("both scans, terms stored", "baseline scan, terms cached", 0.439, "b", 0, 9, "center"),
    ("transition index", "Meriem's index, top_m=10", 0.435, "b", 6, 2, "left"),
]


def tradeoff(speed: Path) -> None:
    q = json.loads(speed.read_text())["query_ms"]
    plt.rcParams.update({"font.size": 7.5, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.grid(axis="y", color="#e3e3e3", lw=0.6)
    ax.set_axisbelow(True)
    xs = []
    for name, key, y, fam, dx, dy, ha in POINTS:
        x = q[key]
        xs.append(x)
        c, m = (BLUE, "o") if fam == "c" else (ORANGE, "s")
        ax.plot(x, y, m, ms=5, color=c, mec="white", mew=0.7, zorder=3 if fam == "b" else 4, alpha=0.9)
        ax.annotate(name, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                    fontsize=6.3, color="#222222")
    scans = [q[k] for _, k, _, _, _, _, _ in POINTS[:2] + POINTS[7:9]]
    ax.annotate("scans, with and without motion filter", (min(scans) * 0.8, 0.4415), xytext=(min(scans) / 25, 0.4485),
                ha="center", va="center", fontsize=6.3, color="#222222",
                arrowprops=dict(arrowstyle="-", color=GREY, lw=0.6))
    ax.set_xscale("log")
    ax.set_xlim(min(xs) / 3, max(xs) * 4)
    ax.set_ylim(0.365, 0.452)
    ax.set_xlabel("time per query, 200 pairs, V100 (ms, log scale)")
    ax.set_ylabel("mAP (117 queries, 5 folds)")
    ax.plot([], [], "o", ms=5, mec="white", mew=0.7, color=BLUE, label="shared-space clustering")
    ax.plot([], [], "s", ms=5, mec="white", mew=0.7, color=ORANGE, label="logistic from/to heads")
    ax.legend(loc="lower right", frameon=False, fontsize=6.3, handletextpad=0.2)
    fig.tight_layout(pad=0.3)
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "tradeoff.pdf")
    fig.savefig(OUT / "tradeoff.png", dpi=200)


def pipeline(pair_id: str = "038279", query: tuple[int, int] = (10, 2), wd: float = 10.0, k: int = 8) -> None:
    """The patch model on one pair, fitted on the training pairs of the fold that holds it out."""
    import torch

    from change_retrieval.data import PairIndex, load_images, load_label_mask
    from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups
    from change_retrieval.patches import COL, GRID, PatchFromTo, PatchStore

    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [t for t, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    folds = spatial_folds(spatial_groups(load_coords(index.ids), 5000.0), 5, 0)
    i = index.ids.index(pair_id)
    tr = next(tr for tr, te in folds if i in te)
    m = PatchFromTo(queries, wd, top_k=k, store=PatchStore()).fit(None, tr, index)
    with torch.no_grad():
        e = torch.as_tensor(m.store.pair(i), device=m.a.device)
        pb = m.before.log_proba(e[0])[:, COL[query[0]]].exp().cpu().numpy().reshape(GRID, GRID)
        pa = m.after.log_proba(e[1])[:, COL[query[1]]].exp().cpu().numpy().reshape(GRID, GRID)
    img15, img = load_images(pair_id)
    lbl = load_label_mask(pair_id)
    truth = (lbl[..., 0] > 0) & (lbl[..., 2] == query[0]) & (lbl[..., 1] == query[1])

    plt.rcParams.update({"font.size": 8})
    fig, axes = plt.subplots(1, 5, figsize=(7.1, 1.9), constrained_layout=True)
    panels = [("2015 photo", img15[..., :3], None), ("recent photo", img[..., :3], None),
              ("P(was herbaceous),\n2015 head", img15[..., :3], pb),
              ("P(is pervious),\nrecent head", img[..., :3], pa),
              ("product, same patch\n(pair score: top-$k$ mean)", img[..., :3], pb * pa)]
    for ax, (title, base, heat) in zip(axes, panels):
        ax.imshow(base, alpha=1 if heat is None else 0.55)
        if heat is not None:
            ax.imshow(heat, cmap="magma", alpha=0.75, extent=(0, 512, 512, 0), interpolation="nearest", vmin=0, vmax=heat.max())
        ax.set_title(title, fontsize=8)
        ax.set_xticks([]), ax.set_yticks([])
    axes[-1].contour(truth, levels=[0.5], colors=[AQUA], linewidths=1.2)
    ys, xs = np.nonzero(truth)
    j = np.argsort(xs)[len(xs) // 2]
    axes[1].annotate("new dirt path", (xs[j], ys[j]), xytext=(250, 470), color="white", fontsize=7.5, ha="center",
                     arrowprops=dict(arrowstyle="->", color="white", lw=1))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "pipeline.pdf")
    fig.savefig(OUT / "pipeline.png", dpi=200)


# Shares of wrong pairs by the classes they share with the query, from figures/near_misses.png
# (scripts/make_figures.py near_misses(), out-of-fold patch from/to scores, all queries and folds).
NEAR = {"wrong pairs in\nthe top 10": (0.24, 0.38, 0.09, 0.29), "a random\nwrong pair": (0.13, 0.11, 0.02, 0.74)}


def near_misses() -> None:
    plt.rcParams.update({"font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.4, 1.25))
    names = ["right before class", "right after class", "both, other spots", "neither"]
    colors = [BLUE, ORANGE, AQUA, "#c3c2b7"]
    for row, (label, shares) in enumerate(NEAR.items()):
        x = 0.0
        for k, v in enumerate(shares):
            ax.barh(row, v - 0.004, left=x, height=0.62, color=colors[k], label=names[k] if row == 0 else None)
            if v > 0.06:
                ax.text(x + 0.012, row, f"{v:.0%}", va="center", fontsize=7, color="white" if k < 2 else "#222222")
            x += v
    ax.set_yticks([0, 1], list(NEAR))
    ax.invert_yaxis()
    ax.set_xlim(0, 1), ax.set_xticks([])
    ax.tick_params(axis="y", length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.42, 0.0), handlelength=1,
              columnspacing=1)
    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "near_misses.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / "near_misses.png", dpi=200, bbox_inches="tight", pad_inches=0.02)


def _style(ax):
    ax.grid(axis="y", color="#e3e3e3", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


def _save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def scaling(speed: Path) -> None:
    """Query time vs database size, from the 'scaling' block of the speed_all job (V100)."""
    rows = json.loads(speed.read_text())["scaling"]
    n = [r["N"] for r in rows]
    scan = [r["baseline scan, terms cached: query_ms"] for r in rows]
    look = [r["index top_m=10: query_ms"] for r in rows]
    plt.rcParams.update({"font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.4, 1.45))
    _style(ax)
    ax.plot(n, scan, "-o", color=ORANGE, ms=4, lw=2)
    ax.plot(n, look, "-s", color=BLUE, ms=4, lw=2)
    ax.text(n[0], scan[-1], f"scan over stored head outputs: {scan[0]:.2f} → {scan[-1]:.1f} ms",
            ha="left", va="center", fontsize=6.5)
    ax.text(n[-1] * 0.9, look[-1] * 2.2, f"transition index lookup, {np.mean(look) * 1000:.1f} µs", ha="right",
            va="bottom", fontsize=6.5)
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xticks(n, [f"{x:,}" for x in n])
    ax.minorticks_off()
    ax.set_xlabel("pairs in the database (resampled)")
    ax.set_ylabel("ms per query (V100)")
    _save(fig, "scaling")


# Transition index vs top_m, 5 folds (README Table 1): (top_m, mAP, mAP rare, recall, bytes per pair)
TOPM = [(1, 0.347, 0.276, 0.58, 143), (3, 0.419, 0.383, 0.81, 246), (5, 0.428, 0.392, 0.88, 328),
        (10, 0.435, 0.406, 0.95, 481), ("all", 0.439, 0.417, 1.00, 2765)]


def topm() -> None:
    plt.rcParams.update({"font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.4, 1.5))
    _style(ax)
    b = [t[4] for t in TOPM]
    ax.plot(b, [t[1] for t in TOPM], "-o", color=BLUE, ms=4, lw=2, label="all queries")
    ax.plot(b, [t[2] for t in TOPM], "-s", color=ORANGE, ms=4, lw=2, label="rare queries (3–9 positives)")
    for m, a, r, rec, x in TOPM:
        ax.annotate(f"$m$={m}\n{rec:.0%}", (x, a), xytext=(0, 5), textcoords="offset points", ha="center",
                    va="bottom", fontsize=5.8, color="#444444")
    ax.set_xscale("log")
    ax.set_xticks([150, 300, 500, 1000, 2700], ["150 B", "300 B", "500 B", "1 KB", "2.7 KB"])
    ax.minorticks_off()
    ax.set_ylim(0.25, 0.47)
    ax.set_xlabel("index storage per pair (log scale)")
    ax.set_ylabel("mAP")
    ax.legend(frameon=False, fontsize=6.3, loc="lower right")
    _save(fig, "topm")


# mAP, 5 spatial folds (README "All numbers"): (method, all, rare)
LADDER = [("Random", 0.040, 0.030), ("Change magnitude", 0.068, 0.066), ("Per-change classifier", 0.234, 0.182),
          ("From/to, pair", 0.337, 0.301), ("Patch, pair labels", 0.421, 0.385),
          ("Patch, pixel labels", 0.438, 0.417)]


def ladder() -> None:
    plt.rcParams.update({"font.size": 7.5})
    fig, ax = plt.subplots(figsize=(3.4, 1.75))
    y = np.arange(len(LADDER))[::-1]
    h = 0.38
    ax.barh(y + h / 2, [r[1] for r in LADDER], h * 0.92, color=BLUE, label="all 117 queries")
    ax.barh(y - h / 2, [r[2] for r in LADDER], h * 0.92, color=ORANGE, label="46 rare queries")
    for yi, (_, a, r) in zip(y, LADDER):
        ax.text(a + 0.006, yi + h / 2, f"{a:.3f}", va="center", fontsize=6)
        ax.text(r + 0.006, yi - h / 2, f"{r:.3f}", va="center", fontsize=6)
    ax.set_yticks(y, [r[0] for r in LADDER])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 0.5)
    ax.set_xlabel("mAP (5 spatial folds)")
    ax.grid(axis="x", color="#e3e3e3", lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=6.3, loc="upper right")
    _save(fig, "ladder")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--speed", type=Path, default=None, help="speed_all cuda json (default: the latest)")
    a = ap.parse_args()
    if a.pipeline:
        pipeline()
    else:
        speed = a.speed or sorted((ROOT / "outputs").glob("speed_all_cuda_*.json"))[-1]
        tradeoff(speed)
        near_misses()
        scaling(speed)
        topm()
        ladder()
