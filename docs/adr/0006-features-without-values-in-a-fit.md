# 6. A feature without values in a fit is left out of that fit

- **Status:** accepted
- **Date:** 2026-12-09

## Context

Every weather feature in the schema is optional, and `Forecaster.train` builds
its pipeline from the columns the training frame carries. A consumer that
switches to a weather provider delivering a feature its history lacks — `ghi`,
`dni` and `dhi` are the case that was reported — trains on a frame in which
that column exists but is missing in every row except the latest few.

Under scikit-learn 1.9.1 that training raised:

```
ValueError: window shape cannot be larger than input array shape
  sklearn/ensemble/_hist_gradient_boosting/binning.py, _find_binning_thresholds
```

`_find_binning_thresholds` returns early for a column with exactly one distinct
non-missing value, but not for one with none, and `sliding_window_view` on the
empty array raises. With tuning on, every fit of the search failed; without it,
the first fit in `_evaluate` did.

What matters is not the column in the whole frame but the column in the rows
of each single fit, and those differ:

- `_evaluate` fits on the training part of the last `TimeSeriesSplit` fold.
- `_hyperparametertuning` fits on the training part of each of the two
  `TimeSeriesSplit` folds, the first of which is the earliest third of the
  rows, and `HalvingGridSearchCV` subsamples those further on its early rungs.
- `PFISelector` fits its internal estimator on the first 90 % of whatever rows
  it is given and measures importance on the last 10 %.

A column whose values only start late is therefore empty in some fits and not
in others, and inside `PFISelector` it can be empty in the estimator's rows
while it carries values in the holdout.

## Decision

1. **`PFISelector` only fits and scores columns that have a value in its own fit
   rows.** `fit` determines which columns carry at least one non-missing value
   in the first 90 %, fits the internal estimator and runs
   `permutation_importance` on those alone, and records an importance of 0 with
   a spread of 0 for the others. Such a column is never selected: not by its
   importance, not as the partner of a cyclical pair, and not by the fallback
   that keeps everything when nothing measurably helps — that fallback now
   keeps every column that could be fitted. The final model only sees the
   selected columns, so it never sees an empty one either, and
   `selected_features` in `ModelMetadata` never lists one. `transform` selects
   by name, so a prediction frame that carries a dropped column with values
   still predicts, and the values are ignored.
2. **scikit-learn moves to 1.10.0.** 1.10.0 fits a column without any
   non-missing value. With it and without the change to `PFISelector`, the
   reproduction above trains, with and without tuning.

Both are done. The second removes the crash at its source; the first makes
the outcome independent of how a given scikit-learn release bins an empty
column, and states in `pvlearn`'s own code that a feature the selector could
not fit is not a feature the model uses. When every column has a value in the
selector's fit rows, `fit` makes exactly the calls it made before.

## Alternatives

**A separate pipeline step before `feature_selector`** that drops columns
without values in `fit` and keeps the rest in `transform`. It sees the same
rows the selector sees, not the rows the selector's internal estimator is
fitted on. A column with values only in the last 10 % of a fit passes such a
step and still reaches the estimator empty. The check has to sit where the
split happens, which is inside `PFISelector`.

**A minimum share of non-missing values per column, decided once in `train`.**
One decision for the whole frame cannot follow the per-fit subsets listed
above. To be safe it would have to require values in the earliest rows of the
first tuning fold, which a column from a newly added provider only reaches
after its history has filled most of the training window. Until then the
feature would be unusable even in the fits that could use it.

**Imputation** before the booster. `HistGradientBoostingRegressor` learns at
every split on which side missing values go; replacing them with a constant
makes a missing measurement indistinguishable from a real one with that value.
It would also have to be fitted per fit, for the same reason the minimum share
cannot be decided once.

**Waiting for scikit-learn.** The fix was already released as 1.10.0, and it is
taken (decision 2). It is not taken alone, for the reason given under
*Decision*.

### Measurements

`scripts/measure_sparse_features.py` simulates the provider switch on the
reference dataset. It adds a `ghi` column filled from `uv_index` and leaves it
missing in all but the latest share of the training rows. The holdout always
carries values. *Empty fits* counts the calls to `PFISelector.fit` in which
`ghi` had no value in the rows the selector's estimator is fitted on. Before
this decision, each of them raised under scikit-learn 1.9.1. Without tuning, a
training run calls `PFISelector.fit` twice, once in `_evaluate` and once for
the final model. With tuning, the search adds 53 calls. Measured with
scikit-learn 1.10.0. A frame without `ghi` gives a holdout MAE of 605.3 Wh
without tuning and 609.1 Wh with it.

Without tuning:

| Rows with `ghi` | Empty fits | Native: selected | Native: MAE | Imputed: selected | Imputed: MAE |
|---|---|---|---|---|---|
| last 3 | 2 of 2 | no | 605.3 | no | 605.3 |
| 5 % | 2 of 2 | no | 605.3 | no | 605.3 |
| 25 % | 0 of 2 | no | 616.8 | no | 617.9 |
| 50 % | 0 of 2 | yes | 552.7 | no | 619.7 |
| 75 % | 0 of 2 | no | 616.8 | yes | 550.6 |
| 90 % | 0 of 2 | no | 609.3 | yes | 569.5 |
| 100 % | 0 of 2 | no | 605.3 | no | 605.3 |

With tuning:

| Rows with `ghi` | Empty fits | Native: selected | Native: MAE | Imputed: selected | Imputed: MAE |
|---|---|---|---|---|---|
| last 3 | 55 of 55 | no | 609.1 | no | 609.1 |
| 5 % | 55 of 55 | no | 609.1 | no | 609.1 |
| 25 % | 52 of 55 | no | 630.7 | no | 614.9 |
| 50 % | 26 of 55 | yes | 564.8 | no | 631.8 |
| 75 % | 0 of 55 | no | 616.8 | yes | 560.9 |
| 90 % | 0 of 55 | no | 622.8 | yes | 575.7 |
| 100 % | 0 of 55 | no | 609.1 | no | 609.1 |

The whole run with tuning took 30 minutes for the 15 trainings, about two
minutes each.

**Minimum share.** A threshold that prevents every empty fit would have to lie
between 5 % and 25 % of the rows without tuning, and between 50 % and 75 %
with it. With values in half of the rows, 26 of the 55 fits still see the
column empty. A threshold high enough for tuning keeps a new feature out for
most of the training window, also from the fits that could use it.

**Imputation.** Neither variant is better across the shares. Where a variant
beats the frame without `ghi` — by 36 to 55 Wh without tuning and by 33 to
48 Wh with it — that variant has `ghi` selected. Where it does not, the MAE
lies up to 22.7 Wh above the frame without `ghi`, and which variant gets `ghi`
selected changes from share to share. An unselected `ghi` reaches only the
selector's estimator, so that difference has to come from a different
selection of the other features. The measurement therefore says more about
the noise of the feature selection than about how missing values are handled.
It gives no reason to replace the booster's own handling of missing values.

## Consequences

Training no longer fails when a feature column is empty in the rows of any
single fit. A newly delivered feature takes part as soon as the selector's fit
rows carry it and permutation importance finds it useful.

The feature schema and the persisted artefact are unchanged. Both changes are
carried by a release, which moves `pvlearn_version`, and the scikit-learn pin
moves as well; ADR 0003 therefore rejects every model persisted before, and it
has to be retrained. No other compatibility check is needed.
