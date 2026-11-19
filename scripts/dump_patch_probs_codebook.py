"""OOF patch log-probabilities with date-specific training-only k-means features."""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from change_retrieval.data import PairIndex
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups
from change_retrieval.patches import CLASS_IDS, LinearHead, PatchStore
from qualitative import OUT, latest_cv_with

CHUNK = 4096


def nearest(x, centers):
    # Squared Euclidean distance; the patch norm is constant across centroids.
    return (centers.square().sum(1)[None] - 2 * x @ centers.T).argmin(1)


@torch.no_grad()
def codebook(emb, k):
    x = torch.as_tensor(emb, dtype=torch.float32, device="cuda")
    if k > len(x):
        raise ValueError("--k exceeds the number of sampled training patches")
    for s in range(0, len(x), CHUNK):
        x[s:s + CHUNK] = F.normalize(x[s:s + CHUNK], dim=1)
    rng = torch.Generator(device="cuda").manual_seed(0)
    centers = x[torch.randperm(len(x), device="cuda", generator=rng)[:k]].clone()
    for _ in range(20):
        sums, counts = torch.zeros_like(centers), torch.zeros(k, device="cuda")
        for s in range(0, len(x), CHUNK):
            batch = x[s:s + CHUNK]
            labels = nearest(batch, centers)
            sums.index_add_(0, labels, batch)
            counts += torch.bincount(labels, minlength=k)
        occupied = counts > 0
        centers[occupied] = sums[occupied] / counts[occupied, None]
    return centers


@torch.no_grad()
def features(emb, centers, scale):
    x = torch.as_tensor(emb, dtype=torch.float16, device="cuda")
    out = torch.zeros((len(x), x.shape[1] + len(centers)), dtype=x.dtype, device=x.device)
    out[:, :x.shape[1]] = x
    for s in range(0, len(x), CHUNK):
        labels = nearest(F.normalize(x[s:s + CHUNK].float(), dim=1), centers)
        out[s + torch.arange(len(labels), device=x.device), x.shape[1] + labels] = scale
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--scale", type=float, default=1.0)
    args = ap.parse_args()
    if args.k < 1 or not np.isfinite(args.scale):
        ap.error("--k must be positive and --scale must be finite")
    cv = json.loads(latest_cv_with("patch_from_to").read_text())
    a, params = cv["args"], cv["chosen_params"]["patch_from_to"]
    index = PairIndex.load()
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= a["min_total"]]
    folds = spatial_folds(spatial_groups(load_coords(index.ids), a["link_m"]), a["folds"], a["seed"])
    store = PatchStore()
    assert store.ids == index.ids, "patch cache is stale: rerun scripts/cache_patches.py"
    lb = np.zeros((len(index.ids), 1024, len(CLASS_IDS)), np.float16)
    la, fold_of = np.zeros_like(lb), np.zeros(len(index.ids), int)
    for f, (tr, te) in enumerate(folds):
        t = time.time()
        print(f"fold {f + 1}/{len(folds)} starting", flush=True)
        emb, yb, ya, _ = store.sample(tr, n_changed=192, n_other=64, seed=0)
        centers, heads = [], []
        for date, labels in enumerate((yb, ya)):
            centers.append(codebook(emb[date], args.k))
            x = features(emb[date], centers[-1], args.scale)
            heads.append(LinearHead("ce", params[f]["wd"]).fit(x, labels, len(CLASS_IDS)))
            del x
            print(f"fold {f + 1} date {date} fitted in {time.time() - t:.0f} s", flush=True)
        del emb, yb, ya
        with torch.no_grad():
            for i in te:
                pair = store.pair(int(i))
                for date, output in enumerate((lb, la)):
                    x = features(pair[date], centers[date], args.scale)
                    output[i] = heads[date].log_proba(x).cpu().numpy()
                    del x
        fold_of[te] = f
        del heads, centers
        print(f"fold {f + 1}/{len(folds)} done in {time.time() - t:.0f} s (wd={params[f]['wd']})", flush=True)
    np.savez(OUT / f"oof_patch_logp_codebook_k{args.k}_s{args.scale}.npz", lb=lb, la=la,
             fold=fold_of, queries=np.array(queries), k=np.array([p["k"] for p in params]),
             class_ids=np.array(CLASS_IDS))


if __name__ == "__main__":
    main()
