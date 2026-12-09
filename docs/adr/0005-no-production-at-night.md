# 5. No PV production is forecast at night

- **Status:** accepted
- **Date:** 2026-12-09

## Context

`Forecaster` published whatever `HistGradientBoostingRegressor` computed, with
negative values clamped to 0 by `Forecaster.prepare_value`. Nothing else stopped
a positive forecast at night.

A consumer installation reported a constant forecast of about 91 Wh for every
hour between sunset and sunrise, from a model trained with
`model__learning_rate=0.01`, `model__max_depth=10` and `model__max_iter=300`,
a combination `_hyperparametertuning` can pick from its grid. The same symptom
reproduces on the frozen reference dataset: with those parameters every night
hour is forecast at 86 Wh.

The mechanism is the booster's. It starts from the mean target, about 1,553 Wh
on the reference training rows, and each iteration removes `learning_rate` of
the remaining error. Night rows all land in the same leaves, so after 300
iterations at 0.01 roughly 1,553 · 0.99³⁰⁰ ≈ 76 Wh of the starting value is
still left there. With the defaults (`learning_rate=0.1`, `max_iter=100`) the
same computation leaves practically nothing, but the default model is not clean
at night either: it forecasts above 0 in 2,515 of 4,190 night hours, at most
157 Wh, because the training data itself is not clean at night. 551 rows of the
reference dataset that lie fully in the dark carry measured energy above 0.

"Night" here means an interval in which the sun is below the horizon at its
start, its centre and its end, as `pvlearn.night.night_mask` computes it with
astral's refraction-corrected elevation. An interval that has the sun above the
horizon at any of the three points is twilight and is not night.

## Decision

Both of the following, through the one `night_mask` function so that training
and prediction cannot disagree about what night is:

1. **Clamp at publication.** `Forecaster._as_published` sets night intervals to
   0 after `prepare_value`. `predict` and `_evaluate` both go through it, so the
   metrics in `ModelMetadata` score the values that are published. Twilight
   intervals keep the model's value.
2. **Zero the target at training.** `Forecaster.train` sets the target of night
   rows to 0 before tuning, evaluation and the final fit. The rows stay:
   `TimeSeriesSplit` and `PFISelector` work on positions, and dropping rows
   would move every split boundary and change what the selector sees.

The location and interval are those the `SunEncoder` of the same forecaster
uses, `Forecaster.location` and `Forecaster.interval_minutes`.

## Alternatives

Measured with `scripts/measure_night_handling.py` on the reference dataset,
trained on everything but the 720-hour holdout. *Holdout MAE* scores the
published forecast against the measured energy; *day* and *night* split the
holdout by `night_mask`. *Metadata MAE* is what `train` records from its own
evaluation split.

| Parameters | Variant | Holdout MAE | day | night | Night hours > 0 | Metadata MAE |
|---|---|---|---|---|---|---|
| default | none | 607.8 | 868.1 | 8.4 | 2,515 / 4,190 | 733.3 |
| default | clamp only | 605.3 | 868.1 | 0.1 | 0 | (733.3) |
| default | target only | 607.8 | 868.1 | 8.4 | 2,512 / 4,190 | 743.3 |
| default | **both** | **605.3** | **868.1** | **0.1** | **0** | **743.3** |
| lr 0.01, depth 10, iter 300 | none | 680.7 | 939.0 | 85.9 | 4,190 / 4,190 | 768.6 |
| lr 0.01, depth 10, iter 300 | clamp only | 654.7 | 939.0 | 0.1 | 0 | (768.6) |
| lr 0.01, depth 10, iter 300 | target only | 679.8 | 937.7 | 85.9 | 4,190 / 4,190 | 753.7 |
| lr 0.01, depth 10, iter 300 | **both** | **653.8** | **937.7** | **0.1** | **0** | **753.7** |

The metadata MAE in parentheses does not include the clamp: the script switches
the clamp off for training, and `_evaluate` runs inside it. The remaining 0.1 Wh
of night MAE is measured energy in night rows, which the forecast no longer
follows.

**Clamp only** fixes what is published and is the step that removes the
symptom, in every parameter combination. It leaves the training data as it
is, so the booster keeps spending iterations and tree capacity on night rows
that carry noise and the occasional broken measurement.

**Target only** does not fix the symptom. The booster still starts from the
mean and the underfitted combination still forecasts 86 Wh at every night
hour. It is not a fix on its own, but it is what keeps night noise out of
tuning and fitting.

**Both** is chosen. With the default parameters the published daytime forecast
on the holdout is unchanged to the tenth of a Wh. The metadata MAE rises from
733.3 to 743.3 Wh: that number is scored by a model fitted on the evaluation
split's training part, and zeroing the target changes that fit. The cause of
the difference inside that fit has not been isolated further. With the
underfitted parameters both the day MAE and the metadata MAE improve.

**Changing the tuning grid** — dropping `learning_rate=0.01`, or letting it
converge with a larger `model__max_iter` — was not done. Dropping the value
removes parameters that are better for some plants during the day; on the
reference dataset they are worse, so whether they help depends on the data,
which is what the search is for. A larger `max_iter` raises the cost of every
search, and its runtime has not been measured. Neither would make a night
forecast impossible, which the clamp does by construction. scikit-learn
documents that `HistGradientBoostingRegressor` enables `early_stopping` by
default above 10,000 samples, which would bound a larger `max_iter`; that is the
starting point if the grid is revisited.

## Consequences

No forecast is published for an interval with the sun below the horizon
throughout, whatever the model computes and whatever hyperparameters were
found. The recorded metrics score that published forecast.

The feature schema, the pipeline and the persisted artefact are unchanged. A
model trained before this change would load and get the clamp at prediction,
but not the zeroed targets. ADR 0003 already rejects it, because the release
that carries this change moves `pvlearn_version`; no other compatibility check
is needed.

`night_mask` evaluates astral's elevation three times per row on every
training and prediction call, in Python. Its cost has not been measured
separately.
