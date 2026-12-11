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
- **Retrieval by lookup.** An inverted transition index preserves the ranking quality (0.439 mAP
  with all transitions, 0.435 with 10 transitions per patch) and answers a query in about 0.001 ms,
  independently of the database size, whereas scoring every pair takes 95 ms for 50,000 pairs.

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

## From ranking to retrieval: the transition index

The patch model above ranks the database by scoring every pair for each query, so the query cost
grows linearly with the number of pairs. Since a query is a pair of classes (at most 19 x 18 = 342
transitions), all scores can instead be computed once, when a pair is added, and stored in an
inverted index.

**Indexing.** Each pair is processed once:
1. The two heads are applied to its 1024 patches. This gives, for every patch, the score of every
   transition: `s_p(a -> b) = log P(was a) + log P(is b)`.
2. Each patch is assigned to the `top_m` transitions with the highest score (`a != b`). The pair is
   added to the list of every transition that at least one of its patches was assigned to. A pair
   with several changes therefore appears in several lists.
3. In each list, the pair is stored with its score for that transition (mean of its `k` best patch
   scores), and the list is sorted by score.

**Querying.** A query `a -> b` returns the first entries of the list of `(a, b)`. It requires no
model evaluation and no pass over the database.

The parameter `top_m` only determines which pairs are listed; it does not change their scores.
With `top_m` covering all transitions, the index reproduces the ranking of the scan (maximum score
difference below 3e-6).

**Definitions.**
- *top_m*: number of transitions each patch is assigned to, namely its `top_m` highest-scoring
  ones. A small `top_m` gives short lists and little storage, but some pairs are not listed under
  transitions they contain.
- *All transitions*: every patch is assigned to all 342 transitions, so every pair appears in every
  list. This version misses no pair and reproduces the scan exactly, at the highest storage cost.
- *Relevant pairs*: for a query `a -> b`, the pairs that contain this transition according to the
  dataset labels (`PROMPT15`).

**Table 1. Retrieval quality and cost of the index** (5 spatial folds, 200 pairs per test fold).
- *mAP*: mean average precision over the 117 queries.
- *mAP (rare)*: mAP over the queries with 3-9 positive pairs.
- *Recall*: share of the relevant pairs that appear in the list of their query.
- *Storage*: memory needed per pair.
- *Query time*: time to return the top 10 pairs.

| method | mAP | mAP (rare) | recall | storage per pair | query time |
|---|---|---|---|---|---|
| scan (score every pair) | 0.439 | 0.417 | 100% | 152 KB | 0.597 ms |
| index, all transitions | 0.439 | 0.417 | 100% | 2.7 KB | 0.0007 ms |
| **index, top_m = 10** | **0.435** | **0.406** | **95%** | **0.47 KB** | **0.0007 ms** |
| index, top_m = 5 | 0.428 | 0.392 | 88% | 0.32 KB | 0.0007 ms |
| index, top_m = 3 | 0.419 | 0.383 | 81% | 0.24 KB | 0.0007 ms |
| index, top_m = 1 | 0.347 | 0.276 | 58% | 0.14 KB | 0.0007 ms |

Indexing costs about 2.4 ms per pair for the heads and 1-2 ms for the insertion, and is done once.

**Scaling.** Query time (top-10 results, CPU) and storage were measured for databases of
increasing size. As the dataset contains only 1,000 pairs, larger databases were obtained by
sampling the real pairs with replacement (the 50,000-pair database contains each pair about 50
times). Since query time and storage depend only on the number of pairs, these databases are used
for timing only; retrieval quality is measured on the real pairs (Table 1).

**Table 2. Query time and storage as the database grows** (top 10 results, CPU).

| number of pairs | query time: scan | query time: index (top_m = 10) | storage: scan | storage: index (top_m = 10) |
|---|---|---|---|---|
| 1,000 | 2.1 ms | 0.0006 ms | 156 MB | 0.5 MB |
| 5,000 | 11.4 ms | 0.0009 ms | 778 MB | 2.4 MB |
| 20,000 | 48.9 ms | 0.0007 ms | 3,113 MB | 9.7 MB |
| 50,000 | 94.7 ms | 0.0008 ms | 7,782 MB | 24 MB |

*Scan*: at query time, the score of every pair is computed from its patches, then the pairs are
sorted. *Index*: the scores are computed once, when a pair is added, and stored in lists sorted by
score; at query time, the first 10 entries of the queried list are read.

The query time of the scan grows linearly with the database size, while the query time of the
index does not depend on it.

## Clustering: one shared space instead of two heads

Instead of a before head and an after head, every patch embedding of **both dates** is placed in
one shared space where each land-cover class has a region (prototypes, clusters or mixture
components). One region model gives every point a soft membership `m(class | z)`, and a change is
a patch that moved between regions:

    s_p(a -> b) = log m(a | z_2015) + log m(b | z_recent) + beta * log ||z_recent - z_2015||

Pair score = mean of the top-k patch scores, as above. `k` and `beta` (grid 0 to 16) are tuned on
an inner split. For a fair comparison the logistic heads get the **same move term** (distance in
the LDA or the raw standardised space), with weight decay, `k` and `beta` tuned on the same split.

**Table 3. Clustering methods vs the logistic patch model** (same 5 spatial folds; Δ = mean
per-query AP difference, 95% bootstrap CI over queries; * = CI excludes 0).

| method | space | regions | mAP | Δ vs logistic | Δ vs logistic + move (raw) |
|---|---|---|---|---|---|
| logistic + move | raw distance | two heads | **0.466** | +0.027 [+0.012, +0.043]* | |
| logistic + move | LDA distance | two heads | 0.448 | +0.008 [-0.003, +0.018] | -0.019 [-0.033, -0.006]* |
| **prototypes** | **LDA (18-d)** | **one centroid per class** | **0.440** | -0.000 [-0.017, +0.016] | -0.027 [-0.042, -0.013]* |
| logistic, no move term | | two heads | 0.439 | | -0.027 [-0.043, -0.012]* |
| k-means | LDA | 128 clusters | 0.438 | +0.001 [-0.013, +0.015] | -0.026 [-0.043, -0.010]* |
| GMM | LDA | 64 Gaussians | 0.429 | -0.011 [-0.028, +0.004] | -0.038 [-0.056, -0.021]* |
| k-means | raw | 128 clusters | 0.421 | -0.024 [-0.045, -0.005]* | -0.051 [-0.070, -0.034]* |
| multi-prototypes | LDA | up to 8 centroids per class | 0.416 | -0.026 [-0.046, -0.007]* | -0.053 [-0.070, -0.036]* |
| GMM | PCA (64-d) | 64 Gaussians | 0.414 | -0.031 [-0.053, -0.010]* | -0.058 [-0.077, -0.039]* |
| NCA + prototypes | learned (64-d) | one centroid per class | 0.405 | -0.039 [-0.060, -0.019]* | -0.066 [-0.086, -0.048]* |
| prototypes | raw | one centroid per class | 0.401 | -0.042 [-0.060, -0.024]* | -0.069 [-0.086, -0.052]* |
| prototypes (control) | PCA (18-d) | one centroid per class | 0.388 | -0.058 [-0.078, -0.038]* | -0.085 [-0.106, -0.063]* |

- **Given the same move term, the logistic heads win.** Without it they tie LDA + prototypes;
  with the raw-space move term they are +0.027 [+0.013, +0.042] ahead of it, in all five folds.
- **The LDA projection helps; region shape is second-order within it; NCA (supervised) does not.**
  Same regions, raw -> LDA: prototypes +0.042*, k-means +0.025*, GMM +0.019*. Inside LDA, k-means
  (+0.001) and GMM (-0.011) match one prototype per class; only multi-prototypes trail (-0.026*).
  NCA vs raw prototypes: +0.003 [-0.014, +0.020]. Other adjacent gaps in the ranking are not
  significant.
- **No bucket is LDA's strength.** vs the logistic heads: common +0.009 [-0.009, +0.030], rare
  +0.002 [-0.032, +0.036]. A rare query has a median of 1 held-out positive per fold (none in 33%
  of fold-query cells), so rare-bucket differences are mostly noise.
- **Date mixing is mostly a dimension effect.** A linear 2015-vs-recent classifier on unchanged
  held-out patches (5 folds) reaches 0.80 in the raw space, 0.64 after PCA-64, 0.55-0.58 after
  random 18-d projections, 0.55 after PCA-18 and 0.52 after LDA. PCA-18 prototypes mix the dates
  almost as well yet are the worst method (0.388), so mixing does not explain LDA's gain; its
  class separation does (region accuracy 0.69 / 0.74 vs 0.57 / 0.61 for PCA-18).
- **Moving matters, measured on all held-out patches:** changed patches move a median 5.37 units in
  the LDA space, unchanged ones 2.28; the inner split picks `beta` = 2-3 in every fold.
- **Speed:** Table 4.

### Skipping work, and clustering as an index

- **Motion filter** (`scripts/change_filter.py`): after fitting, patches whose two embeddings barely
  differ (1 - cos below a threshold set on training pairs) are not scored. Keeping 90% of the truly
  changed patches scores 42% of all patches; LDA + prototypes stays at 0.440. It skips patches,
  never whole pairs.
- **A, hard cells** (`scripts/cluster_index.py`): k-means cells in the LDA space, each named after
  its majority class; a patch is filed under (cell name 2015, cell name now) if it moved more than
  tau; a query reads one list, ranked by patch count. Joint-date cells (0.293) and LSH buckets
  (0.339) do worse.
- **D:** the pairs listed by A, reranked with the clustering scan's score.
- **Soft regions** (`scripts/cluster_index_soft.py`): each region keeps a class distribution, each
  patch is filed under its best few transitions with a weight (region log-probabilities + beta *
  log move), and a pair scores by its k best weights. No classifier; everything tuned on the inner
  split.

**Table 4. Accuracy and speed.** mAP and recall: 5 spatial folds. Times: one job on one V100 (`scripts/speed_all.py`),
fold 1, 200 pairs, 20 queries, median of 5 runs; index lookups are the mean of 20,000 back-to-back calls.
The LDA solve and the hard-cell search run on the CPU even in the GPU run. Fit: second of two runs.

| method | mAP | recall | fit | add a pair | one query | kept per pair |
|---|---|---|---|---|---|---|
| clustering scan (LDA + prototypes) | 0.440 | 100% | 18 s | 0 | 526 ms | 4.2 MB |
| + motion filter (90%) | 0.440 | 100% | 18 s | not timed | 362 ms | 1.7 MB |
| + memberships cached (no filter) | 0.440 | 100% | 18 s | 2.6 ms | 0.18 ms | 156 KB |
| A: 512 hard cells, tau = 4 | 0.373 | 68% | 18 + 2.4 s | 3.3 ms | 0.8 us | 136 B |
| D: 1,024 hard cells, clustering rerank | 0.417 | 69% | 18 + 4.6 s | 3.7 ms | 68 ms | 4.2 MB |
| D, memberships cached | 0.417 | 69% | 18 + 4.6 s | not timed | 0.21 ms | 156 KB |
| **soft regions, mean of 4 seeds** | **0.428** | 96% | 18 + 0.5 s | 3.0 ms | 0.8 us | 676 B |
| logistic scan | 0.439 | 100% | 6.5 s | 0 | 408 ms | 4.2 MB |
| + motion filter (90%) | 0.443 | 100% | 6.5 s | not timed | 242 ms | 1.7 MB |
| + terms cached | 0.439 | 100% | 6.5 s | 2.0 ms | 0.18 ms | 152 KB |
| transition index, top_m = 10 | 0.435 | 95% | 6.5 s | 2.4 ms | 0.8 us | 481 B |
| transition index, all transitions | 0.439 | 100% | 6.5 s | 2.4 ms | 0.8 us | 2.7 KB |

**Scaling, same job (V100).** Databases resampled from the 200 test pairs (timing only); scan over
stored head outputs vs. transition index (top_m = 10): 1,000 pairs 0.45 ms vs 0.77 us (156 MB vs
0.48 MB); 5,000: 1.54 ms vs 0.76 us; 20,000: 5.52 ms vs 0.76 us; 50,000: 13.5 ms vs 0.76 us (7.8 GB vs 24 MB).

- **The soft-region index comes close to the clustering scan but does not tie it:** -0.012
  [-0.023, -0.003]* over 4 k-means seeds (0.433, 0.424, 0.427, 0.427). vs the logistic scan: -0.013
  [-0.029, +0.003]; vs the transition index with top_m = 10: -0.006 [-0.025, +0.014]; vs hard
  cells: +0.057 [+0.039, +0.076]*.
- **Filing a patch under several transitions is what helps** (+0.034 [+0.025, +0.045]*). Per-class
  regions (-0.001) and neighbour support (+0.003 [-0.001, +0.008]) bring no significant gain.
- **Doing the work in advance matters more than skipping it.** Skipping still patches: 1.5x (clustering), 1.7x
  (logistic); D: 7.7x; caching the memberships: about 3,000x; an index: a 0.8 us lookup.
- **On GPU clustering has no speed or storage advantage over the logistic heads.** On CPU (8 threads, same
  script) it fits about 5x faster (19 vs 95 s).
- Caveats: A's tau and D's settings were looked at on the test folds (slightly optimistic), and A
  and D have one seed. Absolute times vary between jobs, so compare within the table. Not tested:
  the motion filter before filing, dropping whole pairs with no motion.

Results: `outputs/cluster_cv_shared_20261130_140415.json` (logistic), `..._140418.json`
(clustering), `outputs/cluster_compare_20261130_145818.json`, `outputs/cluster_diag_shared_20261130_144344.json`.
Table 4: `outputs/cluster_index_20261201_132018.json`, `cluster_index_soft_20261202_133034.json` and
`..._rs1` to `_rs3.json`, `change_filter_20261202_103439.json`, `index_baseline_20261203_112553.json`
(transition index refitted on these folds), `speed_all_cuda_20261211_111805.json`. `outputs/` is not versioned.
Code: `src/change_retrieval/clustering.py`. Diagnostics: `scripts/cluster_diagnostics.py`.

## What the results show

![Gain by query frequency](figures/results_by_frequency.png)

**Rare changes gain the most** (0.18 -> 0.42). With 3 to 9 examples, a dedicated classifier has
almost nothing to learn from, while the shared heads learn "was grass" from every change that
starts at grass.

**It's not a few lucky queries.** Each dot is one of the 117 queries. Dots above the diagonal
improved with the patch model: 89 of 117.

<p align="center"><img src="figures/per_query.png" width="400" alt="Per-query AP, pair level vs patch level"></p>

**Wrong answers are mostly near misses.** When a wrong pair makes the top 10, it usually has the
right "before" or "after" class: the model confused conifers with broadleaf trees, or fields with
grassland. A random wrong pair has neither 74% of the time.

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
uv run python scripts/run_index.py         # transition index vs scan, 5 folds, ~40 min on CPU
uv run python scripts/scale_index.py       # query time and storage vs database size, ~8 min
uv run python scripts/run_clustering.py --baseline   # 9 clustering methods + 3 logistic variants (~45 min on a V100, ~6 h on CPU)
uv run python scripts/cluster_compare.py outputs/cluster_cv_shared_*.json   # paired CIs per bucket
uv run python scripts/cluster_diagnostics.py --folds-used 5   # date controls, region accuracy, stillness
uv run python scripts/cluster_index.py --logistic     # hard cells, joint cells, LSH, reranking (~12 min on a V100)
uv run python scripts/cluster_index_soft.py --region-seed 0   # soft-region index, one seed (~55 min on a V100)
uv run python scripts/change_filter.py                # motion filter, 5 folds
uv run python scripts/index_baseline.py               # transition index on the clustering folds
uv run python scripts/speed_all.py                    # every timing of Table 4, one job (needs the soft-region output)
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
  index.py       inverted transition index (offline insertion, lookup queries)
  clustering.py  shared space for both dates, class regions, change = move between regions
  evaluation.py  spatial folds, metrics per fold, chance AP, bootstrap
  metrics.py     AP, AP with unlisted pairs counted as missed, P@k, R@k
scripts/         prepare_data, cache_*, run_cv, run_index, scale_index, screen, qualitative, make_figures
figures/         README figures
```

## Next

- Check whether the labels are consistent for the look-alike classes behind most errors.
- Widen the weight-decay search for the pair-labels-only model (it always picked the largest value).
- Try other ways of pooling patch scores into a pair score.
