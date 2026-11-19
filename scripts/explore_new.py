"""New independent paths for pairs-to-second-hit, on the baseline OOF patch log-probs (no refit).

  weight     asymmetric heads: w * log P_b(a) + (1 - w) * log P_a(b)  (baseline w = 0.5)
  lse        soft pooling: t * log mean exp(s / t) over all 1024 patches (t -> 0 = max)
  noisyor    P(pair has the transition) = 1 - prod(1 - exp(s))
  gate       change gate: s + mu * z(1 - cos(x_before, x_after)) per patch; a transition needs
             the patch to have actually changed, which the two independent heads never check
  combo      gate + 3x3 smoothing of exp(s), then top-k

Note: a per-query prior correction (s - lambda * log prior) is a constant shift for every pair
of a query, so it cannot change any ranking; it is not tested.
Same metric, nested selection and paired bootstrap as explore_clustering.py.
"""

from __future__ import annotations

import json

import numpy as np
import torch

import explore_clustering as E
from change_retrieval.data import PROCESSED

BASE_K = [int(k) for k in E.d["k"]]


def change_z():
    """[N, 1024] standardised (1 - cosine) between the two dates' DINO embeddings, cached."""
    path = E.OUT / "patch_change_cos.npy"
    if not path.exists():
        emb = np.load(PROCESSED / "patch_emb.npy", mmap_mode="r")
        out = np.zeros((E.N, 1024), np.float32)
        for i in range(E.N):
            x = torch.as_tensor(np.asarray(emb[i]), device=E.DEV).float()
            out[i] = (1 - torch.nn.functional.cosine_similarity(x[0], x[1], dim=1)).cpu().numpy()
        np.save(path, out)
    c = np.load(path)
    return torch.tensor((c - c.mean()) / c.std(), device=E.DEV)


def per_fold_k(tk):
    S = np.zeros((E.N, E.NQ))
    for f in range(E.NF):
        S[E.FOLD == f] = tk[BASE_K[f]][E.FOLD == f]
    return S


def pooled(fn):
    """fn(s [N,1024,q]) -> [N,q], over query chunks."""
    return E.per_query_chunks(lambda s, qs: fn(s))


def main():
    rows = {}
    base = E.rank2(per_fold_k(E.all_topk(lambda s, qs: s)))

    def rep(name, R, picks=""):
        s = E.summary(R)
        d = E.paired(base, R)
        rows[name] = {"geo": float(s["geo"]), "median": float(s["median"]), "dlog": list(d), "picks": str(picks)}
        E.log(f"{name:36s} geo {s['geo']:5.2f} median {s['median']:4.1f} "
              + "dlog {:+.3f} [{:+.3f}, {:+.3f}]  ".format(*d) + str(picks)[:80])

    rep("baseline (k per fold)", base)
    smooth = lambda s: E.box(s.exp(), 3).clamp_min(1e-12).log()
    rep("3x3 smoothing (reference)", *E.nested({k: E.rank2(v) for k, v in E.all_topk(lambda s, qs: smooth(s)).items()}))

    var = {}
    for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
        lb, la = E.LB.float() * (2 * w), E.LA.float() * (2 * (1 - w))
        for k, S in E.all_topk(lambda s, qs: E.patch_scores(qs, lb, la)).items():
            var[(w, k)] = E.rank2(S)
        del lb, la
    rep("asymmetric head weight w x k", *E.nested(var))

    var = {t: E.rank2(pooled(lambda s: t * (torch.logsumexp(s / t, 1) - np.log(1024)))) for t in [0.05, 0.1, 0.25, 0.5, 1, 2]}
    rep("LSE pooling, t", *E.nested(var))
    R = E.rank2(pooled(lambda s: torch.log1p(-torch.exp(torch.log1p(-s.exp().clamp(max=1 - 1e-6)).sum(1)) + 1e-12)))
    rep("noisy-OR pooling", R)

    cz = change_z()
    var, var2 = {}, {}
    for mu in [0, 0.25, 0.5, 1, 2]:
        g = lambda s: s + mu * cz[:, :, None]
        for k, S in E.all_topk(lambda s, qs: g(s)).items():
            var[(mu, k)] = E.rank2(S)
        for k, S in E.all_topk(lambda s, qs: smooth(g(s))).items():
            var2[(mu, k)] = E.rank2(S)
    rep("change gate mu x k", *E.nested(var))
    rep("change gate + 3x3 smoothing", *E.nested(var2))
    (E.OUT / "new_rank2.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
