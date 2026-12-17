# Change Retrieval in Bitemporal Aerial Imagery

Given a land-cover transition `a -> b` (2015 class -> current class), return the image pairs that
contain it, out of 1,000 pairs of aerial tiles. The change does not need to be localised.

The report is in `report/report.tex` (PDF: `report/report.pdf`).

## Method

1. **Patch classifiers.** Two multinomial logistic regressions on frozen DINO patch embeddings
   (1,024-d, one per 16 x 16 px patch): the *before* classifier predicts the 2015 class of a
   patch, the *after* classifier its current class.
2. **Scoring.** A patch scores `log p_B(a) + log p_A(b) + beta * log ||x_now - x_2015||`; a pair
   scores the mean of its `k` best patches.
3. **Transition index.** When a pair is added, every patch keeps its `m` best transitions and the
   pair is inserted, with its score, into the sorted list of each of them. A query reads the top of
   one list.

## Main results (5-fold spatial cross-validation, 117 queries)

| Model | mAP |
|---|---|
| Random | 0.040 |
| Change magnitude | 0.068 |
| One classifier per transition | 0.234 |
| Pair-level from/to | 0.337 |
| Best clustering variant (centroids, LDA space) | 0.440 |
| **Logistic regression, patch level** | **0.460** |

- Logistic regression is significantly better than every clustering variant, in all five folds.
- The index with `m = 10` keeps 97% of the relevant pairs and loses 0.002 mAP, with 0.48 KB per
  pair. It answers a query in about 0.001 ms, against 117 ms for scoring all 50,000 pairs.

## Repository

```
src/change_retrieval/   data loading, evaluation, models
  data.py               pairs, transitions, masks, embeddings
  evaluation.py         spatial folds, AP / mAP, paired bootstrap
  features.py, metrics.py   pooled pair features, ranking metrics
  patches.py            patch store and patch-level logistic model (PatchFromTo)
  clustering.py         shared-space clustering models
  index.py              transition index
  models.py, baselines.py   pair-level baselines
scripts/                experiments used in the report (see below)
  exploration/          preliminary explorations, not used in the report
report/                 report source, figures and the scripts that draw them
tests/                  unit tests
```

## Installation

Python 3.11 or later and [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync
```

This installs the exact versions in `uv.lock`: PyTorch 2.14, scikit-learn 1.9, NumPy 2.5, SciPy and
Matplotlib. A GPU is used if available; all reported results were obtained on a CPU.

## Reproduce

The images, masks and DINO embeddings, provided by the ECEO lab, are on Zenodo ([doi:10.5281/zenodo.25311693](https://doi.org/10.5281/zenodo.25311693)).
Run from the repository root:

```bash
uv run python scripts/download_data.py      # data/
uv run python scripts/prepare_data.py       # data/processed/
uv run python scripts/cache_features.py     # pooled pair features (baselines)
uv run python scripts/cache_patches.py      # patch embeddings and labels
uv run python scripts/run_cv.py --methods random change_magnitude per_transition_probe factorized_from_to  # baselines (Fig. 3)
uv run python scripts/run_index.py --method patch_move --tag cv5_move        # main model and index (Table II, Fig. 6)
uv run python scripts/run_index.py --method patch_from_to --tag cv5_base     # same, without the movement term
uv run python scripts/run_clustering.py --methods cluster_lda_proto cluster_lda_kmeans cluster_lda_gmm \
    cluster_kmeans cluster_proto cluster_pca18_proto                         # clustering (Fig. 5)
uv run python scripts/cluster_accuracy.py   # nearest-centroid accuracy, raw vs LDA
uv run python scripts/scale_index.py --move-beta 3                           # costs vs database size (Fig. 7, Table III)
uv run python scripts/error_breakdown.py outputs/index_<timestamp>_cv5_move.json  # errors (Fig. 4)
uv run python report/make_example_figure.py # Fig. 2
uv run python report/make_figures.py        # Figs. 3-7 from outputs/
uv run pytest
```

Results are written to `outputs/`; the figure scripts point to the result files used in the report.
Times were measured on one CPU (Intel Core Ultra 7 255H, 32 GB RAM).
