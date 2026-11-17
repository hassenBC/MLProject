# Change Retrieval in Bitemporal Aerial Imagery

**Task.** Given a change such as `grass -> building`, find the image pairs (2015 vs recent) that
contain it, out of 1000 aerial tiles. We rank the pairs; we don't need to say *where* the change is.

**Constraint of this first deliverable.** Only simple (linear) classifiers on frozen DINO
embeddings: no image decoding, no deep network training.

![Each idea adds to the last](figures/results_ladder.png)

**Main results**
- **Splitting the question helps.** Asking "what disappeared?" and "what appeared?" separately beats
  one classifier per change (0.234 -> 0.337 mAP), because rare changes borrow from common ones.
- **Asking both questions on the same 3 m patch helps more** (0.337 -> 0.438).
- **Most of that gain needs no extra labels.** Trained with the pair's change list alone, the
  patch model reaches 0.421; per-pixel masks add only 0.02.

## How it works

DINO cuts each 512 x 512 photo into a 32 x 32 grid of patches (about 3 m each) and describes every
patch with 1024 numbers. We train two logistic regressions on those numbers:

1. **Before head:** "what was this patch in 2015?" (one of the land-cover classes)
2. **After head:** "what is this patch now?"

For the query `a -> b`, every patch gets the score P(was a) x P(is b), and the pair gets the
average of its best few patches.

![How it works on one pair](figures/how_it_works.png)

Each head alone lights up large areas: plenty of the photo was grass, and plenty of it is pervious
now. Only the new path is **both**. Requiring the two answers on the same patch filters out each
head's own mistakes, which is where most of the gain comes from.

## What the results show

![Gain by query frequency](figures/results_by_frequency.png)

**Rare changes gain the most** (0.18 -> 0.42). With 3 to 9 examples, a dedicated classifier has
almost nothing to learn from, while the shared heads learn "was grass" from every change that
starts at grass.

<img src="figures/per_query.png" width="380" align="right" alt="Per-query AP, pair level vs patch level">

**It's not a few lucky queries.** Each dot is one of the 117 queries. Dots above the diagonal
improved with the patch model: 89 of 117.

**Wrong answers are mostly near misses.** When a wrong pair makes the top 10, it usually has the
right "before" or "after" class: the model confused conifers with broadleaf trees, or fields with
grassland. A random wrong pair has neither 74% of the time.

<br clear="right">

![Near misses](figures/near_misses.png)

<details>
<summary><b>All numbers</b> (mAP, 5 spatial folds)</summary>

| method | all | common | medium | rare |
|---|---|---|---|---|
| random | 0.040 | 0.069 | 0.035 | 0.030 |
| change magnitude (no learning) | 0.068 | 0.078 | 0.065 | 0.066 |
| one classifier per change | 0.234 +- 0.020 | 0.287 | 0.245 | 0.182 |
| from / to, pair level | 0.337 +- 0.014 | 0.380 | 0.342 | 0.301 |
| back-off (per-change correction on top of from/to) | 0.337 +- 0.018 | 0.382 | 0.345 | 0.294 |
| patch from / to, pair labels only | 0.421 +- 0.016 | 0.461 | 0.427 | 0.385 |
| **patch from / to, per-pixel labels** | **0.438 +- 0.018** | **0.469** | **0.440** | **0.417** |
| *ablation:* plain image averages instead of change-weighted | 0.153 | 0.133 | 0.142 | 0.184 |
| *ablation:* "after" head only / "before" head only | 0.196 / 0.129 | | | |
| *analysis:* pair level with all cross-talk pairs removed | 0.352 | 0.405 | 0.358 | 0.307 |
| *ceiling:* pair-level from/to with perfect heads | 0.650 | 0.599 | 0.601 | 0.761 |
| *ceiling:* patch from/to with perfect heads | 1.000 | 0.999 | 1.000 | 1.000 |
| chance (expected AP of a random ranking) | 0.043 | 0.066 | 0.041 | 0.031 |

Paired bootstrap over queries (95% CI): from/to vs one-per-change +0.111 [+0.087, +0.137];
patch (per-pixel) vs pair-level from/to +0.109 [+0.085, +0.134]; patch (pair labels) +0.089
[+0.067, +0.112]; per-pixel vs pair labels +0.020 [+0.003, +0.039].
</details>

<details>
<summary><b>How we evaluate</b></summary>

- **Query** = a transition `before -> after`. The 117 transitions with at least 3 pairs, grouped
  as common (30+ pairs), medium (10-29) and rare (3-9).
- **Metric:** mAP (mean average precision): for each query, how high the correct pairs are ranked,
  averaged over queries. Also P@10 and R@10 in `outputs/cv_*.json`.
- **Spatial 5-fold cross-validation:** tiles within 5 km of each other always land in the same fold,
  since neighbouring tiles look alike and would leak.
- **Tuning** (weight decay, number of pooled patches) on an inner split of the training folds only.
- **Caveat:** a held-out fold has a median of 3 correct pairs per query, so rare-query numbers are
  noisy.
- **Robustness checks** from adversarial reviews: same ranking of methods with 30 km groups, other
  fold seeds, and labels rebuilt at any pixel threshold. Ranking "busy" pairs first scores only
  0.06-0.09.
</details>

<details>
<summary><b>Data notes</b></summary>

- 1000 pairs, 512 x 512 px. 2015 image is RGB; the recent one adds NIR and elevation.
- `LBL15` masks: channel 0 = changed, channel 1 = class in the **recent** image, channel 2 = class
  in **2015**. (Checked: where labels say vegetation became sealed, the recent photo is the green one
  in 99% of pairs.) Transitions are stored as `(before, after) = (cat2, cat1)`.
- 151 distinct transitions, long-tailed. Listed transitions cover at least 524 px, so the lists
  look like "changes above a minimum area".
- Embeddings: DINO-like ViT, `[1024, 32, 32]` per image (16 px patches).

Open questions for the supervisor: confirm the channel order; the exact area threshold; which
DINO model produced the embeddings.
</details>

## Run it

```bash
uv sync                                    # Python env with CUDA torch
uv run python scripts/prepare_data.py      # unzip data/, write data/processed/
uv run python scripts/cache_features.py    # pooled pair features
uv run python scripts/cache_patches.py     # patch embeddings (4.2 GB memmap) + patch labels
uv run python scripts/run_cv.py            # pair-level methods, ~20 min on GPU
uv run python scripts/run_cv.py --methods factorized_from_to patch_from_to patch_mil   # ~80 min
uv run python scripts/qualitative.py       # top-5 retrieval figures -> outputs/figures/
uv run python scripts/make_figures.py      # README figures -> figures/
uv run pytest
```

Data zips (not versioned) go in `data/fsc180/FSC180_retrieval.zip` and `data/cafedino/CAFEDINO.zip`.

```
src/change_retrieval/
  data.py        paths, classes, label parsing, embedding loading
  features.py    change-weighted pooling of patch embeddings
  models.py      GPU logistic regression; pair-level rankers
  patches.py     patch-level heads (per-pixel and pair labels), patch ceiling
  evaluation.py  spatial folds, metrics per fold, chance AP, bootstrap
  metrics.py     AP, P@k, R@k
scripts/         prepare_data, cache_*, run_cv, qualitative, make_figures
figures/         README figures
```

## Next

- Check whether the labels are consistent for the look-alike classes behind most errors.
- Widen the weight-decay search for the pair-labels-only model (it always picked the largest value).
- Try other ways of pooling patch scores into a pair score.
