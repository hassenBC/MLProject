"""Query time and storage vs database size: scan, dense score table, inverted transition index.

Timing only (no quality): the heads are fitted once on the training pairs of spatial fold 0 with
fixed hyper-parameters (wd 10, k 8, the values selected on fold 0); every pair is passed once
through the heads; databases of N pairs are drawn from these log-probs with replacement.

Methods, all returning the top-10 pairs for a query a -> b:
- scan:   score every pair from its patch log-probs (top-k mean of patch scores), then top-10
          (what PatchFromTo does; storage = patch log-probs of both heads)
- table:  precomputed [N, 342] pair scores; query = top-10 of one column (O(N), no patch work)
- index:  inverted lists sorted offline; query = first 10 entries (top_m = 10 and exact)

Usage: uv run python -u scripts/scale_index.py [--sizes 1000 5000 20000 50000]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_cv import build, store  # noqa: E402

from change_retrieval.data import PROCESSED, ROOT, PairIndex  # noqa: E402
from change_retrieval.evaluation import load_coords, spatial_folds, spatial_groups  # noqa: E402
from change_retrieval.index import ENTRY_BYTES, TransitionIndex  # noqa: E402
from change_retrieval.patches import COL, DEVICE, N_CLASSES  # noqa: E402

K, WD, CHUNK = 8, 10.0, 2000


def median_ms(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1000)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 5000, 20000, 50000])
    ap.add_argument("--n-queries", type=int, default=10)
    args = ap.parse_args()
    torch.set_num_threads(16)

    index = PairIndex.load()
    feats = dict(np.load(PROCESSED / "features.npz"))
    all_q = index.all_transitions()
    queries = [q for q, n in zip(all_q, index.relevance(all_q).sum(0)) if n >= 3]
    qcols = [(COL[a], COL[b]) for a, b in queries][: args.n_queries]
    tr, _ = spatial_folds(spatial_groups(load_coords(index.ids)), 5, 0)[0]
    model = build("patch_from_to", queries, {"wd": WD, "k": K}).fit(feats, tr, index)
    st = store()
    with torch.no_grad():
        logp = [(model.before.log_proba(e[0]).cpu().half(), model.after.log_proba(e[1]).cpu().half())
                for e in (torch.as_tensor(st.pair(i), device=DEVICE) for i in range(len(index.ids)))]
    print(f"heads fitted and applied to {len(logp)} pairs", flush=True)

    rows = []
    rng = np.random.default_rng(0)
    for n in args.sizes:
        draw = rng.integers(0, len(logp), n)
        LB = torch.stack([logp[i][0] for i in draw])  # [N, P, C] fp16
        LA = torch.stack([logp[i][1] for i in draw])

        def scan(a, b):
            pooled = torch.cat([(LB[s:s + CHUNK, :, a].float() + LA[s:s + CHUNK, :, b].float()).topk(K, dim=1).values.mean(1)
                                for s in range(0, n, CHUNK)])
            return pooled.topk(10).indices

        t0 = time.perf_counter()
        idx_exact = TransitionIndex(N_CLASSES, k=K)
        idx_top10 = TransitionIndex(N_CLASSES, k=K, top_m=10)
        for r, i in enumerate(draw):
            lb, la = logp[i][0].float(), logp[i][1].float()
            idx_exact.add(r, lb, la)
            idx_top10.add(r, lb, la)
        idx_exact.finalize()
        idx_top10.finalize()
        build_s = time.perf_counter() - t0
        # dense table = the exact index's scores laid out as [N, C*C]
        table = np.full((n, N_CLASSES * N_CLASSES), -np.inf, np.float32)
        for (a, b), (r, s) in idx_exact.lists.items():
            table[r, a * N_CLASSES + b] = s

        def table_q(a, b):
            col = table[:, a * N_CLASSES + b]
            return np.argpartition(-col, 10)[:10]

        row = {"N": n,
               "scan_ms": np.mean([median_ms(lambda a=a, b=b: scan(a, b), 3) for a, b in qcols]),
               "table_ms": np.mean([median_ms(lambda a=a, b=b: table_q(a, b), 20) for a, b in qcols]),
               "index_exact_ms": np.mean([median_ms(lambda a=a, b=b: idx_exact.query(a, b, top=10), 200) for a, b in qcols]),
               "index_top10_ms": np.mean([median_ms(lambda a=a, b=b: idx_top10.query(a, b, top=10), 200) for a, b in qcols]),
               "scan_MB": LB.numel() * 2 * 4 / 1e6,  # float32 log-probs, both heads
               "table_MB": table.nbytes / 1e6,
               "index_exact_MB": idx_exact.nbytes() / 1e6,
               "index_top10_MB": idx_top10.nbytes() / 1e6,
               "build_both_indexes_s": build_s}
        rows.append(row)
        print(f"N={n:>6}: query ms  scan {row['scan_ms']:9.2f}  table {row['table_ms']:7.3f}  "
              f"index exact {row['index_exact_ms']:.4f}  top10 {row['index_top10_ms']:.4f} | MB  scan {row['scan_MB']:8.1f}  "
              f"table {row['table_MB']:6.1f}  exact {row['index_exact_MB']:6.1f}  top10 {row['index_top10_MB']:5.1f} | build {build_s:.0f} s", flush=True)
        del LB, LA, table

    out = ROOT / "outputs" / f"scale_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"args": vars(args), "k": K, "wd": WD, "rows": rows}, indent=1, default=float))
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
