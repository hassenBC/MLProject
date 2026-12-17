"""Figures for the change gate (scripts/exploration/explore_new.py): strength sweep, signal check, example maps"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import explore_clustering as E
import explore_new as N
from change_retrieval.data import load_images
from change_retrieval.patches import PatchStore
from clustering_figures import FIG, GREEN, RED, qname, save, short
from make_figures import AQUA, BLUE, GRIDC, INK, MUTED, ORANGE

MUS = [0, 0.25, 0.5, 1, 2]
CZ = N.change_z()
smooth = lambda s: E.box(s.exp(), 3).clamp_min(1e-12).log()


def gated(mu, sm):
    return E.all_topk(lambda s, qs: (smooth if sm else (lambda x: x))(s + mu * CZ[:, :, None]))


def pct(base, R):
    return [(np.exp(v) - 1) * 100 for v in E.paired(base, R)]


def fig_sweep(base):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for sm, c, lab in [(False, ORANGE, "change gate"), (True, AQUA, "change gate + 3x3 smoothing")]:
        rows = []
        for mu in MUS:
            tk = gated(mu, sm)
            rows.append(pct(base, E.nested({k: E.rank2(v) for k, v in tk.items()})[0]))
        r = np.array(rows)
        a1.fill_between(MUS, r[:, 1], r[:, 2], color=c, alpha=0.18, lw=0)
        a1.plot(MUS, r[:, 0], "-o", color=c, lw=2, ms=6, label=lab)
    a1.axhline(0, color=INK, lw=1)
    a1.set_xlabel("gate strength mu (score bonus per SD of patch change)")
    a1.set_ylabel("change in pairs inspected vs baseline (%)")
    a1.set_title("Gain vs gate strength (band = 95% CI)", fontsize=10.5)
    a1.legend(frameon=False, fontsize=9)
    ch = PatchStore().changed[:E.N]
    cz = CZ.cpu().numpy()
    bins = np.linspace(-2, 5, 60)
    a2.hist(cz[~ch], bins, density=True, histtype="stepfilled", color=BLUE, alpha=0.35, label="unchanged patches")
    a2.hist(cz[ch], bins, density=True, histtype="stepfilled", color=ORANGE, alpha=0.45, label="labelled changed patches")
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(ch.ravel(), cz.ravel())
    a2.set_xlabel("standardised 1 - cos(DINO 2015, DINO recent) of the same patch")
    a2.set_yticks([])
    a2.set_title(f"Gate signal alone: AUC {auc:.2f} for labelled change", fontsize=10.5)
    a2.legend(frameon=False, fontsize=9)
    for ax in (a1, a2):
        ax.grid(color=GRIDC, lw=0.8)
    fig.suptitle("The heads never check that a patch changed; adding that check pays",
                 x=0.01, ha="left", weight="bold", fontsize=12)
    save(fig, "gate_sweep.png")


def fig_maps(base, S_base, S_gate, R_gate):
    """A wrong pair the gate pushed down and a correct pair it pulled up, same query"""
    best = None
    for f in range(E.NF):
        i = np.flatnonzero(E.FOLD == f)
        for q in np.flatnonzero(~np.isnan(base[f])):
            if R_gate[f, q] >= base[f, q]:
                continue
            rb = np.argsort(np.argsort(-S_base[i, q]))
            rg = np.argsort(np.argsort(-S_gate[i, q]))
            y = E.Y[i, q]
            neg, pos = np.flatnonzero(~y & (rb < base[f, q])), np.flatnonzero(y)
            if not len(neg):
                continue
            jn, jp = neg[np.argmax(rg[neg] - rb[neg])], pos[np.argmax(rb[pos] - rg[pos])]
            gain = (rg[jn] - rb[jn]) + (rb[jp] - rg[jp])
            if best is None or gain > best[0]:
                best = (gain, q, i[jn], i[jp], (rb[jn], rg[jn]), (rb[jp], rg[jp]))
    _, q, jn, jp, rn, rp = best
    rows = []
    for j in (jn, jp):
        s = E.patch_scores(torch.tensor([q], device=E.DEV))[j, :, 0]
        g = smooth((s + 0.5 * CZ[j])[None, :, None])[0, :, 0].exp()
        rows.append([m.reshape(E.G, E.G).cpu().numpy() for m in (s.exp(), CZ[j], g)])
    vr, vg = max(r[0].max() for r in rows), max(r[2].max() for r in rows)  # one scale for both rows
    fig, axes = plt.subplots(2, 5, figsize=(13, 5.6), constrained_layout=True)
    for row, (j, (r0, r1), ok) in enumerate([(jn, rn, False), (jp, rp, True)]):
        img15, img = load_images(E.INDEX.ids[j])
        raw, chg, g = rows[row]
        panels = [(img15[..., :3], "2015", None, None), (img[..., :3], "recent", None, None),
                  (raw, "patch map  P(was a) x P(is b)", "magma", (0, vr)),
                  (chg, "patch change  1 - cos (z)", "viridis", (-1.5, 4)),
                  (g, "gated (mu=0.5) + 3x3 smoothed", "magma", (0, vg))]
        for c, (im, t, cm, lim) in enumerate(panels):
            ax = axes[row, c]
            ax.imshow(im) if cm is None else ax.imshow(im, cmap=cm, vmin=lim[0], vmax=lim[1], interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(t, fontsize=10.5)
        lab = "correct pair" if ok else "wrong pair"
        axes[row, 0].set_ylabel(f"{lab}\nrank {r0 + 1} -> {r1 + 1}", fontsize=10.5, color=GREEN if ok else RED)
        trans = ", ".join(f"{short(a)}->{short(b)}" for a, b in E.INDEX.transitions[j]) or "no listed change"
        axes[row, 4].set_xlabel(trans[:60], fontsize=8.5)
    fig.suptitle(f"Query {qname(q)}: the gate dims an unchanged path, keeps the changed yard (shared colour scale)",
                 x=0.01, ha="left", weight="bold", fontsize=12)
    save(fig, "gate_maps.png")


if __name__ == "__main__":
    S_base = N.per_fold_k(E.all_topk(lambda s, qs: s))
    base = E.rank2(S_base)
    fig_sweep(base)
    S_gate = gated(0.5, True)[8]
    fig_maps(base, S_base, S_gate, E.rank2(S_gate))
