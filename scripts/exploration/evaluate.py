"""Evaluate the baseline rankers on the test split

Queries are transitions with enough positives in train (to learn) and test (to measure).

Usage: uv run python scripts/exploration/evaluate.py [--min-train-pos 5] [--min-test-pos 3]
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime

import numpy as np

from change_retrieval.baselines import ChangeMagnitudeRanker, LinearProbeRanker, RandomRanker
from change_retrieval.data import PROCESSED, ROOT, PairIndex, load_splits, transition_name
from change_retrieval.metrics import retrieval_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-train-pos", type=int, default=5)
    ap.add_argument("--min-test-pos", type=int, default=3)
    ap.add_argument("--eval-split", default="test", choices=["val", "test"])
    args = ap.parse_args()

    index, splits = PairIndex.load(), load_splits()
    feats = np.load(PROCESSED / "features.npz")
    assert list(feats["ids"]) == index.ids, "features.npz is stale: rerun scripts/cache_features.py"

    tr, te = np.array(splits["train"]), np.array(splits[args.eval_split])
    all_q = index.all_transitions()
    Ytr, Yte = index.relevance(all_q, tr), index.relevance(all_q, te)
    keep = (Ytr.sum(0) >= args.min_train_pos) & (Yte.sum(0) >= args.min_test_pos)
    queries = [q for q, k in zip(all_q, keep) if k]
    Ytr, Yte = Ytr[:, keep], Yte[:, keep]
    print(f"{len(queries)} / {len(all_q)} transitions used as queries; train {len(tr)} pairs, {args.eval_split} {len(te)} pairs")

    X_stats = feats["change_stats"]
    X_probe = np.concatenate([feats["chg1"], feats["chg2"], feats["chg2"] - feats["chg1"], feats["change_stats"]], axis=1)

    methods = {
        "random": (RandomRanker(), X_stats),
        "change_magnitude": (ChangeMagnitudeRanker(column=0), X_stats),
        "linear_probe": (LinearProbeRanker(C=0.1), X_probe),
    }
    results = {}
    print(f"\n{'method':<18} {'mAP':>6} {'P@10':>6} {'R@10':>6}")
    for name, (model, X) in methods.items():
        S = model.fit(X[tr], Ytr).score(X[te])
        r = retrieval_report(S, Yte)
        results[name] = r
        print(f"{name:<18} {r['mAP']:6.3f} {r['P@10']:6.3f} {r['R@10']:6.3f}")
    print(f"(random-ranking mAP reference: {results['random']['random_mAP_ref']:.3f})")

    best = results["linear_probe"]["per_query_AP"]
    print("\nlinear_probe per-query AP (top / bottom 5):")
    order = np.argsort(best)[::-1]
    for i in list(order[:5]) + list(order[-5:]):
        print(f"  {best[i]:.3f}  {transition_name(queries[i])}  (n_test={int(Yte[:, i].sum())})")

    out = ROOT / "outputs" / f"eval_{args.eval_split}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.write_text(json.dumps({"args": vars(args), "queries": queries, "results": results}, indent=1))
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
