"""Out-of-fold per-patch class log-probabilities of the patch from/to heads.

Fits PatchFromTo on each spatial training fold (hyper-parameters from the latest CV run) and
stores, for every held-out pair, log P_before(class) and log P_after(class) for all 1024 patches.
Any patch-level pooling or re-ranking can then be evaluated without refitting.

Writes outputs/oof_patch_logp.npz: lb, la [1000, 1024, 17] float16, fold [1000], queries [Q, 2].
"""

from __future__ import annotations

import json
import time

import numpy as np
import torch

from change_retrieval.data import PairIndex
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups
from change_retrieval.patches import CLASS_IDS, PatchFromTo, PatchStore
from qualitative import OUT, latest_cv_with


def main():
    cv = json.loads(open(latest_cv_with("patch_from_to")).read())
    a, params = cv["args"], cv["chosen_params"]["patch_from_to"]
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= a["min_total"]]
    folds = spatial_folds(spatial_groups(load_coords(index.ids), a["link_m"]), a["folds"], a["seed"])
    store = PatchStore()
    n = len(index.ids)
    lb = np.zeros((n, 1024, len(CLASS_IDS)), np.float16)
    la = np.zeros_like(lb)
    fold_of = np.zeros(n, int)
    for f, (tr, te) in enumerate(folds):
        t = time.time()
        m = PatchFromTo(queries, params[f]["wd"], top_k=params[f]["k"], store=store).fit(None, tr, index)
        with torch.no_grad():
            for i in te:
                e = torch.as_tensor(store.pair(int(i)), device="cuda")
                lb[i] = m.before.log_proba(e[0]).cpu().numpy()
                la[i] = m.after.log_proba(e[1]).cpu().numpy()
        fold_of[te] = f
        print(f"fold {f + 1}/{len(folds)} done in {time.time() - t:.0f} s (k={params[f]['k']}, wd={params[f]['wd']})", flush=True)
    np.savez(OUT / "oof_patch_logp.npz", lb=lb, la=la, fold=fold_of, queries=np.array(queries),
             k=np.array([p["k"] for p in params]), class_ids=np.array(CLASS_IDS))


if __name__ == "__main__":
    main()
