"""Figures for the clustering / pairs-to-second-hit study -> figures/clustering/

Needs outputs/oof_patch_logp.npz, outputs/clustering_rank2_R.npz and outputs/qdesc_*.npy
(scripts/exploration/dump_patch_probs.py, then scripts/exploration/explore_clustering.py).
"""

from __future__ import annotations

import sys

sys.argv = sys.argv[:1]  # explore_clustering reads argv[1] as an alternative input

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle

import explore_clustering as E
from change_retrieval.data import CLASSES, ROOT, load_images
from make_figures import AQUA, BLUE, GRAY, GRIDC, INK, MUTE, MUTED, ORANGE

FIG = ROOT / "figures" / "clustering"
FIG.mkdir(parents=True, exist_ok=True)
GREEN, RED = "#1baf7a", "#e34948"
R = dict(np.load(E.OUT / "clustering_rank2_R.npz"))
BASE = R["baseline (CV-chosen k)"]


def short(c):
    return CLASSES[c].replace(" vegetation", "").replace(" surface", "").replace("swimming_pool", "pool")


def qname(q):
    a, b = E.QUERIES[q]
    return f"{short(a)} -> {short(b)}"


def geo(Rm):
    r = Rm[~np.isnan(Rm)]
    return np.exp(np.log(r).mean())


def save(fig, name):
    fig.savefig(FIG / name, dpi=130)
    plt.close(fig)
    E.log(f"  wrote {name}")


# ------------------------------------------------------------------ scores we need
tk = E.all_topk(lambda s, qs: s)
S_base = np.zeros((E.N, E.NQ))
for f in range(E.NF):
    S_base[E.FOLD == f] = tk[int(E.d["k"][f])][E.FOLD == f]
S_joint = E.all_topk(lambda s, qs: E.box(s.exp(), 3).clamp_min(1e-12).log())[8]
R_joint = E.rank2(S_joint)


def fig_metric_strip():
    """What the metric counts: three real queries, top 25 of one fold, hits marked"""
    inst = [(f, q, BASE[f, q]) for f in range(E.NF) for q in range(E.NQ) if not np.isnan(BASE[f, q])]
    inst.sort(key=lambda t: t[2])
    picks = [inst[len(inst) // 10], inst[len(inst) // 2], inst[int(len(inst) * 0.9)]]
    fig, ax = plt.subplots(figsize=(10, 2.6))
    for row, (f, q, r2) in enumerate(picks):
        i = np.flatnonzero(E.FOLD == f)
        order = i[np.argsort(-S_base[i, q])]
        y = E.Y[order, q]
        for k in range(25):
            ax.add_patch(Rectangle((k, -row - 0.4), 0.85, 0.8, color=GREEN if y[k] else GRIDC, lw=0))
        if r2 <= 25:
            ax.annotate("2nd hit", (r2 - 1 + 0.42, -row + 0.42), (r2 - 1 + 0.42, -row + 0.75), ha="center",
                        fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK, lw=1))
        ax.text(-0.6, -row, f"{qname(q)}\n{int(y.sum())} correct in fold", ha="right", va="center", fontsize=9)
        ax.text(25.4, -row, f"{int(r2)} pairs inspected", va="center", fontsize=10, weight="bold")
    ax.set_xlim(-0.2, 25)
    ax.set_ylim(-2.6, 1)
    ax.set_xticks([0.42] + [k - 1 + 0.42 for k in range(5, 26, 5)], ["1", "5", "10", "15", "20", "25"])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("rank in the model's list (one held-out fold, ~200 pairs)")
    ax.set_title("The metric: walk down the ranking until the second correct pair (green)")
    save(fig, "metric_strip.png")


def fig_cdf():
    rng = np.random.default_rng(0)
    rand = []
    for f in range(E.NF):
        n = (E.FOLD == f).sum()
        for q in np.flatnonzero(~np.isnan(BASE[f])):
            m = int(E.Y[E.FOLD == f, q].sum())
            rand += list(np.sort(rng.random((50, n)).argsort(1)[:, :m], 1)[:, 1] + 1)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for lab, r, c, lw in [("random order", np.array(rand), GRAY, 2), ("baseline (top-k patch score)", BASE, BLUE, 2.4),
                          ("+ 3x3 smoothing of the patch map", R_joint, AQUA, 2),
                          ("strongest connected region", R["strongest region mass"], ORANGE, 2)]:
        r = np.sort(r[~np.isnan(r)])
        ax.step(r, np.arange(1, len(r) + 1) / len(r), where="post", color=c, lw=lw, label=lab)
    ax.axvline(10, color=MUTE, lw=1, ls=":")
    ax.text(10.4, 0.97, "10 pairs", color=MUTED, fontsize=9, va="top")
    ax.set_xscale("log")
    ax.set_xticks([2, 4, 10, 20, 50, 100, 200], ["2", "4", "10", "20", "50", "100", "200"])
    ax.set_xlabel("pairs inspected to find 2 correct (log scale)")
    ax.set_ylabel("share of queries done")
    ax.grid(axis="y", color=GRIDC, lw=0.8)
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Half the queries need 4 pairs or fewer; a tail needs 50+")
    save(fig, "cdf.png")


def codebook_R():
    d = np.load(E.OUT / "oof_patch_logp_codebook_k256_s1.0.npz")
    lb, la = torch.tensor(d["lb"], device=E.DEV), torch.tensor(d["la"], device=E.DEV)
    out = []
    for s in range(0, E.NQ, 16):
        qs = torch.arange(s, min(s + 16, E.NQ), device=E.DEV)
        sc = E.patch_scores(qs, lb, la)
        out.append(torch.stack([sc[E.FOLD == f].topk(int(d["k"][f]), 1).values.mean(1).cpu() for f in range(E.NF)]))
    S = np.zeros((E.N, E.NQ))
    for f in range(E.NF):
        S[E.FOLD == f] = torch.cat([o[f] for o in out], 1).numpy()
    return E.rank2(S)


def fig_forest(Rcb):
    fam = {"spatial (within a pair)": AQUA, "pair-level clusters": BLUE, "patch codebook": ORANGE,
           "interactive feedback": "#6250d6"}
    items = [("3x3 smoothing of the patch map", R_joint, "spatial (within a pair)"),
             ("smoothing class probabilities", R["smooth class probs"], "spatial (within a pair)"),
             ("strongest connected region", R["strongest region mass"], "spatial (within a pair)"),
             ("k-means codebook (K=256) in heads", Rcb, "patch codebook"),
             ("kNN score propagation (DINO)", R["propagate kNN [chg]"], "pair-level clusters"),
             ("kNN score propagation (transition hist.)", R["propagate kNN [hist]"], "pair-level clusters"),
             ("MMR diversification (DINO)", R["mmr [chg]"], "pair-level clusters"),
             ("MMR diversification (transition hist.)", R["mmr [hist]"], "pair-level clusters"),
             ("feedback: similar to hits (global DINO)", R["feedback [chg]"], "interactive feedback"),
             ("feedback: similar to 1st hit (query patches)", R["feedback [query-specific]"], "interactive feedback")]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for j, (lab, Rm, fm) in enumerate(items[::-1]):
        dm, lo, hi = E.paired(BASE, Rm)
        dm, lo, hi = (np.exp([dm, lo, hi]) - 1) * 100
        ax.plot([lo, hi], [j, j], color=fam[fm], lw=2.2, solid_capstyle="round")
        ax.plot(dm, j, "o", color=fam[fm], ms=8, mec="white", mew=1.5)
        ax.text(max(hi, 1) + 0.8, j, f"{dm:+.1f}%", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(range(len(items)), [t[0] for t in items[::-1]])
    ax.set_xlabel("change in pairs inspected vs baseline (geometric mean, %; bars = 95% CI over queries)")
    ax.text(-0.5, len(items) - 0.3, "fewer pairs  <-", ha="right", color=MUTED, fontsize=9)
    ax.text(0.5, len(items) - 0.3, "->  more pairs", ha="left", color=MUTED, fontsize=9)
    ax.set_ylim(-0.6, len(items) + 0.1)
    for k, (fm, c) in enumerate(fam.items()):
        ax.plot([], [], "o", color=c, label=fm)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.grid(axis="x", color=GRIDC, lw=0.8)
    ax.set_title("Only local smoothing of the patch map helps, and only by ~3%")
    save(fig, "forest.png")


def fig_sweeps():
    """Pooled over all folds (no nesting): how each knob moves the geo-mean as it is turned up"""
    Dh = E.descriptors()
    Dq = E.query_descriptors()
    b0 = geo(BASE)
    pct = lambda Rm: (geo(Rm) / b0 - 1) * 100
    panels = []
    ks = E.K_GRID
    panels.append(("top-k pooling size k", ks, [pct(E.rank2(tk[k])) for k in ks], True))
    js = E.all_topk(lambda s, qs: E.box(s.exp(), 3).clamp_min(1e-12).log())
    panels.append(("3x3 patch-map smoothing, k", ks, [pct(E.rank2(js[k])) for k in ks], True))
    ts = [0.02, 0.05, 0.1, 0.2, 0.4]
    panels.append(("connected region: threshold", ts, [pct(E.rank2(E.component_scores(t))) for t in ts], True))
    al = [0, 0.03, 0.1, 0.25, 0.5, 1.0]
    panels.append(("kNN propagation: alpha", al, [pct(E.rank2(E.propagate(S_base, Dh["chg"], 5, a))) for a in al], False))
    panels.append(("MMR: lambda", al, [pct(E.rank2(E.mmr(S_base, Dh["chg"], a))) for a in al], False))
    be = [0, 0.25, 0.5, 1, 2, 4]
    panels.append(("feedback to 1st hit: beta", be, [pct(E.feedback(S_base, Dq, b, 0)) for b in be], False))
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharey=True, constrained_layout=True)
    for ax, (t, x, yv, logx) in zip(axes.ravel(), panels):
        ax.axhline(0, color=INK, lw=1)
        ax.plot(x, yv, "-o", color=BLUE, lw=2, ms=6, mec="white", mew=1.2)
        if logx:
            ax.set_xscale("log")
            ax.set_xticks(x, [str(v) for v in x])
            ax.minorticks_off()
        ax.set_title(t, fontsize=10.5)
        ax.grid(axis="y", color=GRIDC, lw=0.8)
    for ax in axes[:, 0]:
        ax.set_ylabel("% change in pairs inspected\n(geo-mean, vs baseline)")
    fig.suptitle("Turning each knob up: pair-level clustering only ever gets worse", x=0.01, ha="left",
                 weight="bold", fontsize=12)
    save(fig, "sweeps.png")


def fig_tail():
    pos, r2 = [], []
    for f in range(E.NF):
        for q in np.flatnonzero(~np.isnan(BASE[f])):
            pos.append(int(E.Y[E.FOLD == f, q].sum()))
            r2.append(BASE[f, q])
    pos, r2 = np.array(pos), np.array(r2)
    bins = [(2, 2, "2"), (3, 4, "3-4"), (5, 9, "5-9"), (10, 99, "10+")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw=dict(width_ratios=[1.6, 1]))
    rng = np.random.default_rng(0)
    excess = r2 - 2
    for j, (lo, hi, lab) in enumerate(bins):
        m = (pos >= lo) & (pos <= hi)
        a1.scatter(j + rng.uniform(-0.28, 0.28, m.sum()), r2[m], s=12, color=BLUE, alpha=0.45, lw=0)
        a1.plot([j - 0.32, j + 0.32], [np.median(r2[m])] * 2, color=INK, lw=2.5)
        a1.text(j + 0.36, np.median(r2[m]), f"median {np.median(r2[m]):.0f}", va="center", fontsize=9)
        a2.bar(j, excess[m].sum() / excess.sum() * 100, color=BLUE, width=0.62)
        a2.text(j, excess[m].sum() / excess.sum() * 100 + 1.5, f"{excess[m].sum() / excess.sum():.0%}", ha="center", fontsize=9)
    a1.set_yscale("log")
    a1.set_yticks([2, 5, 10, 20, 50, 100, 200], ["2", "5", "10", "20", "50", "100", "200"])
    a1.set_xticks(range(4), [b[2] for b in bins])
    a1.set_xlabel("correct pairs in the held-out fold")
    a1.set_ylabel("pairs inspected (log)")
    a1.set_title("Fewer positives, longer search")
    a2.set_xticks(range(4), [b[2] for b in bins])
    a2.set_xlabel("correct pairs in the held-out fold")
    a2.set_ylabel("% of all extra inspections")
    a2.set_title("Where the wasted inspections are")
    a2.set_ylim(0, 70)
    for ax in (a1, a2):
        ax.grid(axis="y", color=GRIDC, lw=0.8)
    fig.tight_layout()
    save(fig, "tail.png")


def fig_errors():
    def cat(j, a, b):
        ts = E.INDEX.transitions[j]
        fa, tb = any(t[0] == a for t in ts), any(t[1] == b for t in ts)
        return 0 if fa and tb else 1 if fa else 2 if tb else 3

    ahead, rand = np.zeros(4), np.zeros(4)
    for f in range(E.NF):
        i = np.flatnonzero(E.FOLD == f)
        for q in np.flatnonzero(~np.isnan(BASE[f])):
            a, b = E.QUERIES[q]
            order = i[np.argsort(-S_base[i, q])]
            y = E.Y[order, q]
            r2 = np.flatnonzero(y)[1]
            for j in order[:r2][~y[:r2]]:
                ahead[cat(j, a, b)] += 1
            for j in i[~E.Y[i, q]]:
                rand[cat(j, a, b)] += 1
    labs = ["has both classes,\nnot as this change", "right 'before' only", "right 'after' only", "neither class"]
    cols = [INK, AQUA, BLUE, GRAY]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    for row, (v, name) in enumerate([(ahead, "wrong pairs ranked\nbefore the 2nd hit"), (rand, "any wrong pair\nin the fold")]):
        left = 0
        for k in range(4):
            w = v[k] / v.sum() * 100
            ax.barh(row, w - 0.3, left=left, color=cols[k], height=0.62)
            if w > 6:
                ax.text(left + w / 2, row, f"{w:.0f}%", ha="center", va="center", color="white" if k != 3 else INK, fontsize=9.5)
            left += w
        ax.text(-1, row, name, ha="right", va="center", fontsize=9.5)
    handles = [Rectangle((0, 0), 1, 1, color=cols[k]) for k in range(4)]
    ax.legend(handles, labs, frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, -0.12), fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.invert_yaxis()
    ax.set_title("Early mistakes are enriched for half-right pairs, yet most share no class with the query")
    save(fig, "errors.png")


def fig_feedback_hist():
    Dq = E.query_descriptors()
    sims, scs, ys = [], [], []
    for f in range(E.NF):
        i = np.flatnonzero(E.FOLD == f)
        for q in np.flatnonzero(~np.isnan(BASE[f])):
            order = i[np.argsort(-S_base[i, q])]
            y = E.Y[order, q]
            h = order[np.argmax(y)]
            band = order[5:40]
            z = S_base[band, q]
            sims += list(Dq[band, q] @ Dq[h, q])
            scs += list((z - z.mean()) / (z.std() + 1e-9))
            ys += list(E.Y[band, q])
    sims, scs, ys = map(np.array, (sims, scs, ys))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), constrained_layout=True)
    for ax, x, t in [(axes[0], scs, "model score (standardised per query)"), (axes[1], sims, "similarity to the 1st confirmed hit")]:
        bins = np.linspace(np.percentile(x, 1), np.percentile(x, 99), 30)
        ax.hist(x[~ys], bins, density=True, color=GRAY, alpha=0.8, label="wrong pairs")
        ax.hist(x[ys], bins, density=True, color=GREEN, alpha=0.75, label="correct pairs")
        ax.set_xlabel(t)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
    from sklearn.metrics import roc_auc_score
    axes[0].set_title(f"Score separates them: AUC {roc_auc_score(ys, scs):.2f}", fontsize=10.5)
    axes[1].set_title(f"Similarity to the first hit, less: AUC {roc_auc_score(ys, sims):.2f}", fontsize=10.5)
    axes[0].legend(frameon=False)
    fig.suptitle("Candidates ranked 6-40, after the 1st hit is found", x=0.01, ha="left", weight="bold", fontsize=12)
    save(fig, "feedback_hist.png")


def fig_patch_maps():
    """A wrong pair that smoothing pushed down and a correct pair it pulled up, same query"""
    best = None
    for f in range(E.NF):
        i = np.flatnonzero(E.FOLD == f)
        for q in np.flatnonzero(~np.isnan(BASE[f])):
            if R_joint[f, q] >= BASE[f, q]:
                continue
            rb = np.argsort(np.argsort(-S_base[i, q]))
            rj = np.argsort(np.argsort(-S_joint[i, q]))
            y = E.Y[i, q]
            neg = np.flatnonzero(~y & (rb < BASE[f, q]))
            pos = np.flatnonzero(y)
            if not len(neg):
                continue
            jn, jp = neg[np.argmax(rj[neg] - rb[neg])], pos[np.argmax(rb[pos] - rj[pos])]
            gain = (rj[jn] - rb[jn]) + (rb[jp] - rj[jp])
            if best is None or gain > best[0]:
                best = (gain, q, i[jn], i[jp], (rb[jn], rj[jn]), (rb[jp], rj[jp]))
    _, q, jn, jp, rn, rp = best
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), constrained_layout=True)
    for row, (j, (r0, r1), ok) in enumerate([(jn, rn, False), (jp, rp, True)]):
        img15, img = load_images(E.INDEX.ids[j])
        s = E.patch_scores(torch.tensor([q], device=E.DEV))[j, :, 0]
        raw = s.exp().reshape(E.G, E.G).cpu().numpy()
        sm = E.box(s.exp()[None, :, None], 3)[0, :, 0].reshape(E.G, E.G).cpu().numpy()
        vmax = raw.max()
        panels = [(img15[..., :3], "2015", None), (img[..., :3], "recent", None),
                  (raw, "patch map  P(was a) x P(is b)", "magma"), (sm, "3x3 smoothed", "magma"),
                  (raw >= 0.2, "regions with P >= 0.2", "Greys")]
        for c, (im, t, cm) in enumerate(panels):
            ax = axes[row, c]
            if cm is None:
                ax.imshow(im)
            else:
                ax.imshow(im, cmap=cm, vmin=0, vmax=vmax if cm == "magma" else 1, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(t, fontsize=10.5)
        lab = "correct pair" if ok else "wrong pair"
        axes[row, 0].set_ylabel(f"{lab}\nrank {r0 + 1} -> {r1 + 1}", fontsize=10.5, color=GREEN if ok else RED)
        trans = ", ".join(f"{short(a)}->{short(b)}" for a, b in E.INDEX.transitions[j]) or "no listed change"
        axes[row, 4].set_xlabel(trans[:60], fontsize=8.5)
        axes[row, 2].set_xlabel(f"brightest patch P = {vmax:.2f}", fontsize=9)
        if not (raw >= 0.2).any():
            axes[row, 4].text(0.5, 0.5, "no patch reaches 0.2:\nregion score ~ 0", ha="center", va="center",
                              transform=axes[row, 4].transAxes, fontsize=10, color=MUTED)
    fig.suptitle(f"Query {qname(q)}: smoothing favours broad evidence over thin lines and lone patches",
                 x=0.01, ha="left", weight="bold", fontsize=12)
    save(fig, "patch_maps.png")


def fig_hard_query():
    """Thumbnails of what a user actually inspects for a hard query"""
    inst = [(BASE[f, q], f, q) for f in range(E.NF) for q in range(E.NQ) if 12 <= BASE[f, q] <= 16]
    _, f, q = sorted(inst)[len(inst) // 2]
    i = np.flatnonzero(E.FOLD == f)
    order = i[np.argsort(-S_base[i, q])]
    r2 = int(BASE[f, q])
    n = min(r2, 16)
    cols = 8
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 2.55 * rows), constrained_layout=True)
    for k, ax in enumerate(np.atleast_2d(axes).ravel()):
        ax.set_xticks([]), ax.set_yticks([])
        if k >= n:
            ax.axis("off")
            continue
        j = order[k]
        _, img = load_images(E.INDEX.ids[j])
        ax.imshow(img[..., :3])
        ok = E.Y[j, q]
        for sp in ax.spines.values():
            sp.set_visible(True), sp.set_color(GREEN if ok else RED), sp.set_linewidth(4)
        tr = [f"{short(a)}->{short(b)}" for a, b in E.INDEX.transitions[j]]
        ax.set_title(f"#{k + 1}", fontsize=10, color=GREEN if ok else RED, weight="bold")
        ax.set_xlabel("\n".join(tr[:2]) if tr else "no listed change", fontsize=7.5)
    fig.suptitle(f"A hard query, {qname(q)}: {r2} pairs inspected before the 2nd correct one (green)",
                 x=0.01, ha="left", weight="bold", fontsize=12)
    save(fig, "hard_query.png")


if __name__ == "__main__":
    fig_metric_strip()
    fig_cdf()
    fig_forest(codebook_R())
    fig_tail()
    fig_errors()
    fig_feedback_hist()
    fig_patch_maps()
    fig_hard_query()
    fig_sweeps()
