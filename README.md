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

- `ch1`/`cat1` describe the **recent** image and `ch2`/`cat2` the 2015 one: on changed pixels
  labelled ch1 = vegetation, ch2 = building/impervious, the recent image is greener in 99% of 70
  pairs (and the reverse for the opposite case). Transitions are stored as (before, after) =
  (cat2, cat1).

**Open questions for the supervisor**
1. Confirm the channel order above.
2. Exact area threshold used to build `PROMPT15`?
3. Which DINO model produced the embeddings (ViT-L/16-like: 1024-d, 32x32 grid)?

## Setup

```bash
uv sync                                   # creates .venv with torch, sklearn, tifffile, ...
uv run python scripts/prepare_data.py     # extract zips, write data/processed/{pairs,splits}.json
uv run python scripts/cache_features.py   # pool embeddings -> data/processed/features.npz
uv run python scripts/cache_patches.py    # patch embeddings memmap (4.2 GB) + patch labels
uv run python scripts/run_cv.py           # pair-level methods ~20 min; patch_from_to + patch_mil add ~80 min
uv run pytest
```

## Layout

```
src/change_retrieval/
  data.py       paths, class names, label parsing, mask -> transitions, embedding loading
  features.py   patch change map (cosine distance) and pooled pair descriptors
  models.py     GPU logistic regression; per-transition, factorized, back-off and oracle rankers
  patches.py    patch store, patch from/to heads (dense labels and MIL), patch oracle
  evaluation.py spatial groups and folds, per-fold metrics, chance AP, paired bootstrap
  baselines.py  sklearn baselines used by the older evaluate.py
  metrics.py    AP / mAP, P@k, R@k for [n_pairs, n_queries] score matrices
scripts/        prepare_data, cache_features, cache_patches, run_cv (main), qualitative, evaluate (legacy)
tests/          unit tests for metrics and data helpers
notebooks/      exploration
outputs/        evaluation results (json, not versioned)
```

## Evaluation protocol (`scripts/run_cv.py`)

- Query = a transition (before -> after); database = the pairs of a held-out fold; a pair is
  relevant if it contains the transition.
- Queries: the 117 transitions with >= 3 positive pairs in the dataset, bucketed by frequency:
  common (>= 30 pairs, 19 queries), medium (10-29, 52), rare (3-9, 46).
- 5-fold **spatial** cross-validation: tiles within 5 km (single linkage on tile coordinates)
  form a group (391 groups, max 17 tiles) and a group never straddles train/test. 12% of tiles
  have a direct neighbour 102 m away, so a random split leaks.
- Weight decay is tuned on an inner spatial split of each training fold.
- Metrics: mAP (main), P@10, R@10, mean +- std over folds, plus a paired bootstrap over queries
  against the per-transition probe. Chance level is the simulated expected AP of a random
  ranking (~0.04), which is about twice the prevalence at these positive counts.
- Caveat: held-out positives per (query, fold) have median 3; 54% of rare cells have a single
  positive, so rare-bucket AP is noisy.

`scripts/evaluate.py` is the older single random split, kept for quick checks only.

## Methods and results (5-fold spatial CV, mAP)

| method | all | common | medium | rare |
|---|---|---|---|---|
| random | 0.040 | 0.069 | 0.035 | 0.030 |
| change magnitude (no learning) | 0.068 | 0.078 | 0.065 | 0.066 |
| per-transition probe | 0.234 +- 0.020 | 0.287 | 0.245 | 0.182 |
| factorized from/to | 0.337 +- 0.014 | 0.380 | 0.342 | 0.301 |
| factorized, joint inputs | 0.327 | 0.366 | 0.332 | 0.294 |
| back-off probe | 0.337 +- 0.018 | 0.382 | 0.345 | 0.294 |
| patch from/to, pair labels only (MIL) | 0.421 +- 0.016 | 0.461 | 0.427 | 0.385 |
| **patch from/to, dense labels** | **0.438 +- 0.018** | **0.469** | **0.440** | **0.417** |
| ablation: presence only (global means) | 0.153 | 0.133 | 0.142 | 0.184 |
| ablation: from only | 0.129 | 0.193 | 0.143 | 0.065 |
| ablation: to only | 0.196 | 0.194 | 0.174 | 0.233 |
| analysis: factorized with cross-talk pairs removed | 0.352 | 0.405 | 0.358 | 0.307 |
| ceiling: from/to with true labels | 0.650 | 0.599 | 0.601 | 0.761 |
| ceiling: patch from/to with true patch labels | 1.000 | 0.999 | 1.000 | 1.000 |
| chance (expected random AP) | 0.043 | 0.066 | 0.041 | 0.031 |

- **per-transition probe**: one logistic regression per transition on change-weighted pooled
  features. Underfits rare transitions (2-6 training positives).
- **factorized from/to**: two multi-label heads over the 17 classes, "which class disappeared"
  (2015 features) and "which class appeared" (recent features); score(a -> b) =
  log P(from a) + log P(to b). +0.111 mAP over the probe (95% CI [+0.087, +0.137]), wins on 85% of
  queries; covers unseen transitions.
- **back-off probe**: per-transition logistic regression with the (cross-fitted) factorized
  score as an offset, so weight decay shrinks it towards from/to. It selects the strongest
  decay in 4/5 folds and ties from/to: per-transition corrections add nothing at this data size.
- **ablations**: global-mean features halve the score (0.153), so change-weighted pooling
  matters; both heads are needed (to-only 0.196, from-only 0.129).
- **ceiling / cross-talk**: the additive rule confuses a pair with a -> c and d -> b for a -> b;
  even perfect heads reach only 0.650. With the learned heads, though, removing every cross-talk
  pair (using test labels, analysis only) gains just +0.014 (CI [+0.010, +0.018]): cross-talk is
  not the current bottleneck, per-head errors are.
- **patch from/to** (`patches.PatchFromTo`): the same two heads applied to each 16 px patch, tied
  score log P_before(a) + log P_after(b) per patch, pair score = mean of the top-k patches. Trained
  on dense patch labels pooled from `LBL15` (majority ch2 / ch1 per patch). +0.109 over pair-level
  factorized (CI [+0.085, +0.134], wins 76%), +0.128 on rare queries. Chosen (wd, k) per fold:
  (10, 8), (10, 8), (10, 16), (1, 16), (1, 16).
- **patch MIL** (`patches.PatchMIL`): same tied patch scoring, trained from pair-level transition
  labels only (top-k pooled BCE), so it uses exactly the supervision of the pair-level models.
  +0.089 over pair-level factorized (CI [+0.067, +0.112], wins 79%); dense labels add only
  +0.020 on top (CI [+0.003, +0.039]). The gain therefore comes mostly from requiring "was a" and
  "is b" on the same patch, which filters out the heads' scattered errors, not from the richer
  labels. On fold 0, pooling the two heads separately (untied) dropped to 0.215. Caveat: MIL chose
  the largest weight decay of its grid (1.0) in every fold.

Qualitative check (`scripts/qualitative.py`): out-of-fold top-5 pairs of the dense patch model for
the most frequent query of each bucket, written to `outputs/figures/`. Queries chosen by that fixed
rule, not by results. herbaceous -> pervious: 4/5 correct, and the patch scores land on the true
change (expected, since this model is trained on patch labels, but it confirms the score comes
from the right place). impervious -> coniferous:
2/5, the wrong ones contain building -> coniferous or impervious -> deciduous. agricultural ->
herbaceous (most common query): 1/5, fields in another season look like grassland. Over all
queries, 71% of the wrong pairs in a top 10 share the query's before or after class (33% / 47%),
against 26% for a random wrong pair: errors are mostly near misses between look-alike classes.

Robustness checks (adversarial review): same ranking of methods with 30 km spatial groups,
across fold seeds, and with labels re-derived from the masks at any pixel threshold; a ranker
that only puts pairs with many transitions first scores 0.06-0.09, so that is not what the
factorized model exploits.

## Ideas for the method

- Wider weight-decay grid for MIL; other pooling rules (log-sum-exp, learned k).
- Partial queries (`* -> building`, `forest -> *`).
- Text queries via a DINO-text aligned model, if the embeddings support it.
