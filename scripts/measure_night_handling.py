#!/usr/bin/env python3
"""Measure the night handling of `Forecaster` on the frozen reference dataset.

Trains on the reference dataset with the holdout cut off, exactly as
`tests/test_extraction_regression.py` does, once per combination of
hyperparameters and night handling, and prints one row per run:

- `none`: neither the training target nor the published forecast is touched
  at night. This is the behaviour before ADR 0005.
- `clamp`: night intervals are published as 0, the target is left alone.
- `target`: night targets are set to 0 before fitting, the forecast is
  published as the model computes it.
- `both`: what `Forecaster` does since ADR 0005.

The variants without one of the two steps replace `Forecaster._night_mask` on
the instance with an all-false mask for that step, so the library code itself
is the one that runs. Night rows in the summary are those `_night_mask` marks.
`metadata_mae` is recorded inside `train`, so for `none` and `clamp` it does not
include the clamp.

Run from the repository root:

    python scripts/measure_night_handling.py
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pvlearn.config import ForecasterConfig  # noqa: E402
from pvlearn.forecaster import Forecaster  # noqa: E402
from pvlearn.location import Location  # noqa: E402
from tests.conftest import (  # noqa: E402
    BASELINE_METADATA,
    REFERENCE_DATASET,
    REFERENCE_METADATA,
    to_canonical,
)

HYPERPARAMETERS: dict[str, dict | None] = {
    "default": None,
    "lr=0.01, depth=10, iter=300": {
        "model__learning_rate": 0.01,
        "model__max_depth": 10,
        "model__max_iter": 300,
    },
}

VARIANTS = {
    "none": (False, False),
    "clamp": (False, True),
    "target": (True, False),
    "both": (True, True),
}


def load() -> tuple[pd.DataFrame, Location, int]:
    reference = pd.read_parquet(REFERENCE_DATASET).sort_values("_time")
    data = to_canonical(reference.reset_index(drop=True))
    location = Location(**json.loads(REFERENCE_METADATA.read_text())["location"])
    data["time"] = data["_time"].dt.tz_convert(location.timezone)
    holdout = json.loads(BASELINE_METADATA.read_text())["holdout_rows"]
    return data, location, holdout


def run(
    data: pd.DataFrame,
    location: Location,
    holdout: int,
    hyperparameters: dict | None,
    zero_target: bool,
    clamp: bool,
) -> dict[str, float | int]:
    forecaster = Forecaster(
        location, ForecasterConfig(interval_minutes=60, hyperparametertuning=False)
    )
    forecaster.hyperparameters = hyperparameters
    night = forecaster._night_mask(data)

    def without_night(enabled: bool) -> AbstractContextManager:
        if enabled:
            return nullcontext()
        return patch.object(
            forecaster,
            "_night_mask",
            lambda rows: np.zeros(len(rows), dtype=bool),
        )

    with without_night(zero_target):
        forecaster.train(data.iloc[:-holdout])
    with without_night(clamp):
        published = asyncio.run(forecaster.predict(data.drop(columns="energy")))
    predicted = published["energy"].to_numpy()
    actual = data["energy"].to_numpy()
    in_holdout = np.zeros(len(data), dtype=bool)
    in_holdout[-holdout:] = True

    def mae(mask: np.ndarray) -> float:
        return round(float(np.abs(predicted[mask] - actual[mask]).mean()), 1)

    assert forecaster.metadata is not None
    return {
        "holdout_mae": mae(in_holdout),
        "holdout_day_mae": mae(in_holdout & ~night),
        "holdout_night_mae": mae(in_holdout & night),
        "night_hours_above_zero": int((predicted[night] > 0).sum()),
        "night_hours": int(night.sum()),
        "night_max_wh": int(predicted[night].max()),
        "metadata_mae": round(forecaster.metadata.metrics.mae, 1),
    }


def main() -> None:
    data, location, holdout = load()
    night_actual = (
        data["energy"].to_numpy()[
            Forecaster(location, ForecasterConfig())._night_mask(data)
        ]
        > 0
    ).sum()
    print(f"night rows with measured energy above 0: {night_actual}")
    print(f"mean training target: {data['energy'].iloc[:-holdout].mean():.1f} Wh")

    for label, hyperparameters in HYPERPARAMETERS.items():
        for variant, (zero_target, clamp) in VARIANTS.items():
            result = run(data, location, holdout, hyperparameters, zero_target, clamp)
            print(json.dumps({"hyperparameters": label, "variant": variant, **result}))


if __name__ == "__main__":
    main()
