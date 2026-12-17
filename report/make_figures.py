"""Report figures from the result files in outputs/

Usage: uv run python report/make_figures.py
"""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
INDEX = ROOT / "outputs" / "index_20261213_164332_cv5_move.json"
SCALE = ROOT / "outputs" / "scale_20261213_172736.json"
B1, B2, B3, B4 = "#0B2E6B", "#2F62C0", "#7FA3E0", "#D3DFF4"
BLUE = B2
SCAN_C, INDEX_C = B3, B1

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42})


# mAP over the 5 spatial folds
LADDER = [("Random", 0.040), ("Change magnitude", 0.068), ("One classifier per transition", 0.234),
          ("Pair-level from/to", 0.337), ("Logistic regression, $\\beta=0$", 0.438),
          ("Clustering, LDA centroids", 0.440),
          ("Logistic regression", 0.460)]


def ladder():
    names = [r[0] for r in LADDER][::-1]
    vals = [r[1] for r in LADDER][::-1]
    fig, ax = plt.subplots(figsize=(3.4, 1.6))
    ax.barh(range(len(names)), vals, height=0.6, color=BLUE)
    for i, v in enumerate(vals):
        ax.text(v + 0.006, i, f"{v:.3f}", va="center", fontsize=7)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.set_xlim(0, 0.55)
    ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xlabel("mAP")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_ladder.pdf")


ERRORS = ROOT / "outputs" / "error_breakdown_move.json"


def errors():
    d = json.loads(ERRORS.read_text())
    rows = [("wrong pairs\nin the top 10", d["top10_wrong"]), ("random\nwrong pair", d["random_wrong"])]
    labels = ["2015 class only", "current class only", "both classes", "neither"]
    cols = [B1, B2, B3, B4]
    fig, ax = plt.subplots(figsize=(3.4, 1.15))
    for y, (_, v) in enumerate(rows):
        left = 0.0
        for x, c in zip(v, cols):
            ax.barh(y, x * 100, left=left, height=0.55, color=c, edgecolor="white", linewidth=0.8)
            if x >= 0.07:
                ax.text(left + x * 50, y, f"{x * 100:.0f}%", ha="center", va="center", fontsize=6.5,
                        color="black" if c in (B3, B4) else "white")
            left += x * 100
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c) for c in cols]
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.42, -0.02), ncol=4, frameon=False,
              handlelength=0.9, columnspacing=0.8, handletextpad=0.3, fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_errors.pdf")


CLUSTER = ROOT / "outputs" / "cluster_cv_shared_20261213_225223.json"
CLUSTER_NAMES = {"cluster_lda_proto": "Centroids, LDA", "cluster_lda_kmeans": "k-means, LDA",
                 "cluster_lda_gmm": "Gaussian mixture, LDA", "cluster_kmeans": "k-means, raw",
                 "cluster_proto": "Centroids, raw", "cluster_pca18_proto": "Centroids, PCA-18"}


def clustering():
    """mAP difference between each clustering variant and logistic regression, with bootstrap CI"""
    from change_retrieval.evaluation import paired_bootstrap

    c = json.loads(CLUSTER.read_text())
    lr = np.array(json.loads(INDEX.read_text())["per_query"]["scan"]["AP_listed"], float)
    lr_map = np.nanmean([np.nanmean(f) for f in lr])
    rows = []
    for key, name in CLUSTER_NAMES.items():
        ap = np.array(c["per_fold_AP"][key], float)
        d, lo, hi, _ = paired_bootstrap(np.nanmean(ap, 0), np.nanmean(lr, 0))
        rows.append((name, np.nanmean([np.nanmean(f) for f in ap]), d, lo, hi))
        print(f"{name:24s} mAP {rows[-1][1]:.3f}  diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    rows = sorted(rows, key=lambda r: r[1])
    y = np.arange(len(rows))
    d = np.array([r[2] for r in rows])
    lo, hi = d - np.array([r[3] for r in rows]), np.array([r[4] for r in rows]) - d
    fig, ax = plt.subplots(figsize=(3.4, 1.65))
    n = len(rows)
    ax.axvline(0, color=B3, ls="--", lw=1)
    ax.errorbar(d, y, xerr=[lo, hi], fmt="o", color=B1, ms=3.5, capsize=2, lw=1)
    ax.plot([0], [n], "D", color=B2, ms=4)
    for yi, r in zip(y, rows):
        ax.text(0.012, yi, f"{r[1]:.3f}", va="center", fontsize=7)
    ax.text(0.012, n, f"{lr_map:.3f}", va="center", fontsize=7)
    ax.text(0.012, n + 0.65, "mAP", fontsize=7)
    ax.set_yticks(list(y) + [n])
    ax.set_yticklabels([r[0] for r in rows] + ["Logistic regression"])
    ax.set_xlim(-0.105, 0.027)
    ax.set_xticks([-0.10, -0.08, -0.06, -0.04, -0.02, 0])
    ax.set_ylim(-0.6, n + 0.6)
    ax.set_xlabel("difference in mAP with logistic regression")
    ax.tick_params(axis="y", length=0)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_clustering.pdf")


def tradeoff():
    s = json.loads(INDEX.read_text())["summary"]
    names = ["top1", "top2", "top3", "top5", "top10", "exact"]
    labels = ["1", "2", "3", "5", "10", "all"]
    kb = [s[n]["bytes_per_pair"] / 1024 for n in names]
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.55))
    scan_map = s["scan"]["AP_listed"]["all"]
    for a, key, title in [(ax[0], "AP_listed", "mAP"), (ax[1], "list_recall", "Recall")]:
        y = [s[n][key]["all"] for n in names]
        a.plot(kb, y, "-o", color=INDEX_C, ms=3, lw=1.2)
        a.axhline(scan_map if key == "AP_listed" else 1.0, color=SCAN_C, ls="--", lw=1)
        for x, v, l in zip(kb, y, labels):
            a.annotate(l, (x, v), textcoords="offset points", xytext=(3, -8), fontsize=6)
        a.set_xscale("log")
        a.set_xticks([0.1, 0.3, 1, 3])
        a.set_xticklabels(["0.1", "0.3", "1", "3"])
        a.minorticks_off()
        a.set_xlabel("storage per pair (KB)")
        a.set_title(title)
    ax[0].text(0.12, scan_map + 0.006, "scan", color=SCAN_C, fontsize=6)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(OUT / "fig_tradeoff.pdf")


def scaling():
    rows = json.loads(SCALE.read_text())["rows"]
    n = [r["N"] for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.6))
    ax[0].plot(n, [r["scan_ms"] for r in rows], "-s", color=SCAN_C, ms=3, lw=1.2, label="scan")
    ax[0].plot(n, [r["index_top10_ms"] for r in rows], "-o", color=INDEX_C, ms=3, lw=1.2, label="index ($m$=10)")
    ax[0].set_ylabel("query time (ms)")
    ax[1].plot(n, [r["scan_MB"] for r in rows], "-s", color=SCAN_C, ms=3, lw=1.2, label="scan")
    ax[1].plot(n, [r["index_top10_MB"] for r in rows], "-o", color=INDEX_C, ms=3, lw=1.2, label="index ($m$=10)")
    ax[1].set_ylabel("storage (MB)")
    for a in ax:
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xlabel("pairs in the database")
    ax[0].legend(frameon=False, loc="center right")
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(OUT / "fig_scaling.pdf")


if __name__ == "__main__":
    ladder()
    errors()
    clustering()
    tradeoff()
    scaling()
    print("saved", *sorted(p.name for p in OUT.glob("fig_*.pdf")))
