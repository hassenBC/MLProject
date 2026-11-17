# Change Retrieval in Bitemporal Aerial Imagery

Change detection is usually a dense task: classify every pixel as changed or not, and with which
semantic transition. This project explores **change retrieval** instead: given a query
transition (e.g. `herbaceous vegetation -> building`), rank a large set of bitemporal image
pairs so that pairs showing that change come first, without localizing it.

## Data

1000 bitemporal pairs (2015 vs recent), 512x512 px, FLAIR land-cover nomenclature.

| What | Where (after `prepare_data.py`) | Format |
|---|---|---|
| 2015 image | `data/fsc180/FSC180_retrieval/IMG15/IMG_<id>.tif` | 512x512x3 uint8 |
| recent image | `data/fsc180/FSC180_retrieval/IMG/IMG_<id>.tif` | 512x512x5 uint8 (RGB, NIR, elevation) |
| change mask + class maps | `data/fsc180/FSC180_retrieval/LBL15/LBL_<id>.tif` | ch0 change 0/255, ch1 class A, ch2 class B |
| transition labels | `data/fsc180/FSC180_retrieval/PROMPT15/<id>.jsonl` | one `{cat1_id, cat2_id, ...}` per line |
| DINO embeddings | `data/cafedino/{IMG15,IMG}_CAFEDINO/IMG_<id>_CAFEDINO.pt` | float32 `[1, 1024, 32, 32]` (16 px patches) |

The two source zips go in `data/fsc180/FSC180_retrieval.zip` and `data/cafedino/CAFEDINO.zip`
(not versioned; the embeddings came from a SwissTransfer link from the supervisor).

What we found about the data:
- 17 classes, 151 distinct transitions, very long-tailed (top: `herbaceous -> agricultural`, 66 pairs;
  many transitions appear only once or twice).
- Transitions per pair: 0 (63 pairs), 1 (382), 2 (266), 3 (165), 4+ (124).
- Each listed transition `(cat1, cat2)` matches changed pixels with `ch1 == cat1` and `ch2 == cat2`
  in `LBL15` (100% of 572 checked). Listed transitions cover >= 524 px each, so the labels look like
  "transitions above a minimum area"; `data.transitions_from_mask` regenerates them with any threshold.
- Some "no change" pairs still have up to ~3% changed pixels (small changes below the threshold).

**Open questions for the supervisor**
1. Is `ch1`/`cat1` the 2015 date (so `cat1 -> cat2` = before -> after)? The code assumes so.
2. Exact area threshold used to build `PROMPT15`?
3. Are pair ids spatially correlated (neighbouring tiles)? If so, a random split leaks; we may need
   a spatial / zone-based split.
4. Which DINO model produced the embeddings (ViT-L/16-like: 1024-d, 32x32 grid)?

## Setup

```bash
uv sync                                   # creates .venv with torch, sklearn, tifffile, ...
uv run python scripts/prepare_data.py     # extract zips, write data/processed/{pairs,splits}.json
uv run python scripts/cache_features.py   # pool embeddings -> data/processed/features.npz
uv run python scripts/evaluate.py         # baselines on the test split
uv run pytest
```

## Layout

```
src/change_retrieval/
  data.py       paths, class names, label parsing, mask -> transitions, embedding loading
  features.py   patch change map (cosine distance) and pooled pair descriptors
  baselines.py  random, change-magnitude (class-agnostic), linear probe per transition
  metrics.py    AP / mAP, P@k, R@k for [n_pairs, n_queries] score matrices
scripts/        prepare_data, cache_features, evaluate
tests/          unit tests for metrics and data helpers
notebooks/      exploration
outputs/        evaluation results (json, not versioned)
```

## Evaluation protocol

- Database = pairs of the eval split; query = a transition; a pair is relevant if it contains it.
- Queries are restricted to transitions with >= 5 positives in train and >= 3 in test (configurable),
  because most of the 151 transitions are too rare to learn or measure.
- Metrics: mAP (main), P@k, R@k, macro-averaged over queries. A random ranking scores ~prevalence.
- Split: random 60/20/20 by pair, seed 0 (see open question 3).

## Baselines

- `random`: lower bound.
- `change_magnitude`: ranks by mean patch cosine distance between dates; same ranking for every
  query. Measures how far "find what changed" gets you without semantics.
- `linear_probe`: one logistic regression per transition on change-weighted pooled embeddings
  (`chg1`, `chg2`, their difference, change stats). First supervised reference.

## Ideas for the method

- Patch-level supervision: `LBL15` gives per-pixel transitions, which can be pooled onto the 32x32
  embedding grid (`data.patch_change_fraction`) to train a patch transition classifier, then
  aggregate by max/top-k over patches for retrieval.
- Compositional queries: score `from = a` and `to = b` separately (classifiers on patch embeddings
  of each date), then combine. That generalizes to rare or unseen transitions.
- Partial queries (`* -> building`, `forest -> *`).
- Text queries via a DINO-text aligned model, if the embeddings support it.
