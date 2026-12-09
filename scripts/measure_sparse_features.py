#!/usr/bin/env python3
"""Measure how `Forecaster` handles a feature that only the latest rows carry.

Simulates a consumer that switched weather providers: the frozen reference
dataset gets a `ghi` column, filled from its own `uv_index` (scaled by 100) so
that the column carries real information, and set to missing in every training
row before the switch. The holdout always carries values, as a forecast from
the new provider would.

For each share of training rows that carry `ghi`, the script trains on the
reference dataset with the holdout cut off and prints one row per run:

- `fits`: how many times `PFISelector.fit` ran, across tuning, evaluation and
  the final fit.
- `empty_fits`: in how many of them `ghi` had no value in the rows the
  selector's internal estimator is fitted on. Before ADR 0006 each of these
  raised `ValueError` under scikit-learn 1.9.1.
- `selected`: whether the final model uses `ghi`.
- `holdout_mae`: MAE of the published forecast on the holdout.

`variant` is one of:

- `absent`: no `ghi` column at all. This is the model a minimum share decided
  in `train` produces for every share below its threshold.
- `native`: `ghi` stays missing before the switch; what `Forecaster` does.
- `imputed`: missing `ghi` values are replaced with the median of the training
  rows that carry one, before `train` sees the data.

Run from the repository root, with `--tuning` to run the hyperparameter search
in every training:

    python scripts/measure_sparse_features.py [--tuning]
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pvlearn.config import ForecasterConfig  # noqa: E402
from pvlearn.forecaster import Forecaster, PFISelector  # noqa: E402
from pvlearn.location import Location  # noqa: E402
from tests.conftest import (  # noqa: E402
    BASELINE_METADATA,
    REFERENCE_DATASET,
    REFERENCE_METADATA,
    to_canonical,
)

FEATURE = "ghi"
ENCODED = f"num__{FEATURE}"
SHARES: list[float | int] = [3, 0.05, 0.25, 0.5, 0.75, 0.9, 1.0]


def load() -> tuple[pd.DataFrame, Location, int]:
    reference = pd.read_parquet(REFERENCE_DATASET).sort_values("_time")
    data = to_canonical(reference.reset_index(drop=True))
    location = Location(**json.loads(REFERENCE_METADATA.read_text())["location"])
    data["time"] = data["_time"].dt.tz_convert(location.timezone)
    holdout = json.loads(BASELINE_METADATA.read_text())["holdout_rows"]
    return data, location, holdout


def with_feature(data: pd.DataFrame, holdout: int, share: float | int) -> pd.DataFrame:
    """`share` is a fraction of the training rows, or a row count if an int."""
    training_rows = len(data) - holdout
    carrying = share if isinstance(share, int) else round(training_rows * share)
    values = data["uv_index"].astype(float) * 100.0
    values.iloc[: training_rows - carrying] = np.nan
    return data.assign(**{FEATURE: values})


def imputed(data: pd.DataFrame, holdout: int) -> pd.DataFrame:
    median = data[FEATURE].iloc[:-holdout].median()
    return data.assign(**{FEATURE: data[FEATURE].fillna(median)})


def run(
    data: pd.DataFrame, location: Location, holdout: int, tuning: bool
) -> dict[str, float | int | bool]:
    forecaster = Forecaster(
        location, ForecasterConfig(interval_minutes=60, hyperparametertuning=tuning)
    )
    fits = {"fits": 0, "empty_fits": 0}
    original_fit = PFISelector.fit

    def counting_fit(selector, x_vector, y_vector=None):
        fits["fits"] += 1
        if ENCODED in x_vector.columns:
            fit_rows = x_vector[ENCODED].iloc[: selector._holdout_start(len(x_vector))]
            fits["empty_fits"] += int(fit_rows.isna().all())
        return original_fit(selector, x_vector, y_vector)

    with patch.object(PFISelector, "fit", counting_fit):
        forecaster.train(data.iloc[:-holdout])

    published = asyncio.run(forecaster.predict(data.drop(columns="energy")))
    predicted = published["energy"].to_numpy()[-holdout:]
    actual = data["energy"].to_numpy()[-holdout:]
    assert forecaster.metadata is not None
    return {
        **fits,
        "selected": ENCODED in forecaster.metadata.selected_features,
        "holdout_mae": round(float(np.abs(predicted - actual).mean()), 1),
    }


def main() -> None:
    tuning = "--tuning" in sys.argv[1:]
    data, location, holdout = load()

    result = run(data, location, holdout, tuning)
    print(json.dumps({"variant": "absent", "share": 0, **result}))

    for share in SHARES:
        sparse = with_feature(data, holdout, share)
        for variant, frame in (
            ("native", sparse),
            ("imputed", imputed(sparse, holdout)),
        ):
            result = run(frame, location, holdout, tuning)
            print(json.dumps({"variant": variant, "share": share, **result}))


if __name__ == "__main__":
    main()
