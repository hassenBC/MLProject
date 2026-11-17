"""Extract the raw zips, build the pair index and a fixed train/val/test split.

Writes:
    data/processed/pairs.json   [{"id": "000027", "transitions": [[10, 3], ...]}, ...]
    data/processed/splits.json  {"train": [row indices], "val": [...], "test": [...]}
    data/processed/coords.csv   id,x,y tile corner in Lambert-93 metres (for spatial CV)

Usage: uv run python scripts/prepare_data.py [--seed 0] [--val 0.2 --test 0.2]
"""

from __future__ import annotations

import argparse
import collections
import json
import zipfile

import numpy as np

from change_retrieval.data import DATA, EMB_DIR, FSC_DIR, PROCESSED, parse_transitions, transition_name


def extract(zip_path, dest, marker):
    if marker.exists():
        print(f"already extracted: {marker}")
        return
    if not zip_path.exists():
        raise SystemExit(f"missing {zip_path}")
    print(f"extracting {zip_path} -> {dest} ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val", type=float, default=0.2)
    ap.add_argument("--test", type=float, default=0.2)
    args = ap.parse_args()

    extract(DATA / "fsc180" / "FSC180_retrieval.zip", DATA / "fsc180", FSC_DIR / "PROMPT15")
    extract(DATA / "cafedino" / "CAFEDINO.zip", EMB_DIR, EMB_DIR / "IMG_CAFEDINO")

    label_ids = sorted(p.stem for p in (FSC_DIR / "PROMPT15").glob("*.jsonl"))
    emb_ids = {p.name.split("_")[1] for p in (EMB_DIR / "IMG_CAFEDINO").glob("*.pt")}
    emb15_ids = {p.name.split("_")[1] for p in (EMB_DIR / "IMG15_CAFEDINO").glob("*.pt")}
    ids = [i for i in label_ids if i in emb_ids and i in emb15_ids]
    dropped = len(label_ids) - len(ids)
    print(f"{len(ids)} pairs with labels and both embeddings ({dropped} dropped)")

    pairs = [{"id": i, "transitions": parse_transitions((FSC_DIR / "PROMPT15" / f"{i}.jsonl").read_text())} for i in ids]
    PROCESSED.mkdir(parents=True, exist_ok=True)
    (PROCESSED / "pairs.json").write_text(json.dumps(pairs))

    # tile top-left coordinates (Lambert-93, metres) from the GeoTIFF tie points, for spatial CV
    import tifffile

    rows = ["id,x,y"]
    for i in ids:
        with tifffile.TiffFile(FSC_DIR / "IMG" / f"IMG_{i}.tif") as t:
            tp = t.pages[0].tags["ModelTiepointTag"].value
        rows.append(f"{i},{tp[3]:.1f},{tp[4]:.1f}")
    (PROCESSED / "coords.csv").write_text("\n".join(rows) + "\n")

    # legacy single random split (scripts/evaluate.py); the main protocol is spatial CV (run_cv.py)
    perm = np.random.default_rng(args.seed).permutation(len(ids))
    n_test, n_val = int(len(ids) * args.test), int(len(ids) * args.val)
    splits = {
        "test": sorted(perm[:n_test].tolist()),
        "val": sorted(perm[n_test : n_test + n_val].tolist()),
        "train": sorted(perm[n_test + n_val :].tolist()),
    }
    (PROCESSED / "splits.json").write_text(json.dumps(splits))
    print({k: len(v) for k, v in splits.items()})

    counts = collections.Counter(tuple(t) for p in pairs for t in p["transitions"])
    print(f"{len(counts)} distinct transitions; {sum(not p['transitions'] for p in pairs)} pairs without change")
    print("most frequent:")
    for t, c in counts.most_common(10):
        print(f"  {c:4d}  {transition_name(t)}")


if __name__ == "__main__":
    main()
