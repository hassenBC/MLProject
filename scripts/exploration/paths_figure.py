"""Overview of every path explored for pairs-to-second-hit, plus a calibration figure for the heads

The forest numbers are the paired dlog-rank results vs the logistic baseline [95% CI over queries],
as printed by scripts/exploration/explore_clustering.py, scripts/exploration/explore_svm.py (incl. EXTRA=1) and the
head comparison (outputs/oof_patch_logp_{svm,rff_lr,rff_svm,codebook_k256_s1.0}.npz).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from change_retrieval.data import ROOT
from make_figures import AQUA, BLUE, GRIDC, INK, MUTED, ORANGE

FIG = ROOT / "figures" / "clustering"
VIOLET, RED = "#6250d6", "#e34948"

PATHS = [  # (family, label, dlog, lo, hi)
    ("Pooling inside a pair", "3x3 smoothing of the patch map", -0.033, -0.055, -0.011),
    ("Pooling inside a pair", "smoothing class probabilities", -0.003, -0.020, 0.014),
    ("Pooling inside a pair", "strongest connected region", 0.105, 0.074, 0.137),
    ("Patch heads", "k-means codebook (K=256) features", 0.004, -0.012, 0.021),
    ("Patch heads", "linear SVM (squared hinge, calibrated)", 0.093, 0.045, 0.147),
    ("Patch heads", "RBF kernel (random features) + logistic", 0.016, -0.014, 0.050),
    ("Patch heads", "RBF kernel (random features) + SVM", 0.114, 0.053, 0.183),
    ("Re-ranking the pair list", "kNN score propagation (DINO)", -0.002, -0.009, 0.005),
    ("Re-ranking the pair list", "MMR diversification (transition hist.)", -0.003, -0.014, 0.006),
    ("Re-ranking the pair list", "RankSVM, 11 pooling features", 0.018, -0.015, 0.052),
    ("Re-ranking the pair list", "RankSVM, query-balanced {top-8, smoothed}", -0.033, -0.057, -0.008),
    ("Re-ranking the pair list", "RankSVM + look-alike competitor margins", 0.034, -0.020, 0.090),
    ("Feedback while browsing", "cosine to confirmed hits (global DINO)", -0.008, -0.016, -0.000),
    ("Feedback while browsing", "cosine to 1st hit (query patches)", -0.003, -0.014, 0.007),
    ("Feedback while browsing", "exemplar-SVM (+ pseudo-negatives)", -0.003, -0.019, 0.012),
    ("Feedback while browsing", "exemplar-SVM (inspected negatives only)", -0.007, -0.025, 0.011),
    ("New independent methods", "asymmetric head weights", -0.005, -0.020, 0.011),
    ("New independent methods", "log-sum-exp pooling", 0.067, 0.045, 0.089),
    ("New independent methods", "change gate (1 - cos DINO)", -0.058, -0.113, -0.006),
    ("New independent methods", "change gate + 3x3 smoothing", -0.079, -0.129, -0.031),
]  # noisy-OR pooling (+80%) is off this scale and left out
FAM = {"Pooling inside a pair": AQUA, "Patch heads": ORANGE, "Re-ranking the pair list": BLUE,
       "Feedback while browsing": VIOLET,
       "New independent methods": RED}


def fig_paths():
    fig, ax = plt.subplots(figsize=(9.5, 9))
    y, ticks, labels, prev = 0, [], [], None
    for fam, lab, d, lo, hi in PATHS:
        if fam != prev:
            y -= 0.6 if prev else 0
            ax.text(-24, y, fam.upper(), fontsize=8.5, color=MUTED, weight="bold", va="center")
            y -= 1
            prev = fam
        p = (np.exp([d, lo, hi]) - 1) * 100
        sig = lo > 0 or hi < 0
        ax.plot(p[1:], [y, y], color=FAM[fam], lw=2.2, solid_capstyle="round")
        ax.plot(p[0], y, "o", color=FAM[fam] if sig else "white", mec=FAM[fam], mew=2, ms=8)
        ax.text(24.8, y, f"{p[0]:+.1f}%", va="center", fontsize=9, color=INK, ha="right")
        ticks.append(y), labels.append(lab)
        y -= 1
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(ticks, labels)
    ax.set_xlim(-13.5, 25)
    ax.set_ylim(y + 0.4, 0.8)
    ax.set_xlabel("change in pairs inspected vs logistic baseline (geometric mean, %; 95% CI over queries)")
    ax.grid(axis="x", color=GRIDC, lw=0.8)
    ax.text(-0.4, 0.45, "fewer pairs", ha="right", color=MUTED, fontsize=9)
    ax.text(0.4, 0.45, "more pairs", ha="left", color=MUTED, fontsize=9)
    ax.set_title("Twenty paths; what pays: checking the patch changed, and smoothing (filled = CI excludes 0)")
    fig.savefig(FIG / "all_paths.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def fig_calibration():
    """Reliability of the 'before' head on held-out patches: LR vs SVM margins vs calibrated SVM"""
    lab = np.load(ROOT / "data" / "processed" / "patch_labels.npz")
    from change_retrieval.patches import COL
    yb = np.vectorize(COL.get)(lab["before"]).astype(int)  # [1000, 1024]
    out = ROOT / "outputs"
    heads = [("logistic (baseline)", np.load(out / "oof_patch_logp.npz")["lb"], 1, BLUE),
             ("linear SVM, margins as logits", np.load(out / "oof_patch_logp_svm.npz")["zb"], 1, RED),
             ("linear SVM, temperature 2", np.load(out / "oof_patch_logp_svm.npz")["zb"], 2, ORANGE)]
    rng = np.random.default_rng(0)
    rows = rng.choice(1000, 300, replace=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4), constrained_layout=True)
    bins = np.linspace(0, 1, 11)
    for name, z, T, c in heads:
        z = z[rows].astype(np.float32) * T
        p = np.exp(z - z.max(2, keepdims=True))
        p /= p.sum(2, keepdims=True)
        conf, pred = p.max(2).ravel(), p.argmax(2).ravel()
        ok = pred == yb[rows].ravel()
        idx = np.clip(np.digitize(conf, bins) - 1, 0, 9)
        acc = [ok[idx == b].mean() if (idx == b).sum() > 50 else np.nan for b in range(10)]
        a1.plot((bins[:-1] + bins[1:]) / 2, acc, "-o", color=c, lw=2, ms=5, label=name)
        a2.hist(conf, bins=40, range=(0, 1), histtype="step", lw=2, color=c, density=True)
    a1.plot([0, 1], [0, 1], color=MUTED, ls=":", lw=1)
    a1.set_xlabel("stated confidence of the top class")
    a1.set_ylabel("how often it is right")
    a1.set_title("Calibration of the 'was' head", fontsize=11)
    a1.legend(frameon=False, fontsize=8.5)
    a2.set_xlabel("stated confidence of the top class")
    a2.set_yticks([])
    a2.set_title("How confident each head claims to be", fontsize=11)
    for ax in (a1, a2):
        ax.grid(color=GRIDC, lw=0.8)
    fig.suptitle("The score multiplies two probabilities, so it needs honest ones: hinge-loss margins are not",
                 x=0.01, ha="left", weight="bold", fontsize=12)
    fig.savefig(FIG / "calibration.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    fig_paths()
    fig_calibration()
