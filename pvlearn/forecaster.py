import json
import logging
import time
from asyncio import Event
from datetime import datetime
from json import JSONDecodeError
from math import ceil
from os import replace
from pathlib import Path
from typing import Any, cast

from joblib import Memory, dump, load
from numpy import where, zeros
from numpy.typing import NDArray
from pandas import DataFrame, Series
from pydantic import ValidationError
from sklearn import clone
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.experimental import enable_halving_search_cv  # noqa: F401
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import HalvingGridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline

from pvlearn.config import ForecasterConfig
from pvlearn.encoders import (
    CategoricalEncoder,
    CyclicalEncoder,
    SunEncoder,
    TimeEncoder,
)
from pvlearn.exceptions import (
    InsufficientDataError,
    ModelNotTrainedError,
    SchemaMismatchError,
)
from pvlearn.location import Location
from pvlearn.metadata import ModelMetadata, ModelMetrics
from pvlearn.night import night_mask
from pvlearn.schema import (
    CATEGORICAL_FEATURES,
    CYCLICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_FEATURE,
    TIME_FEATURE,
)

logger = logging.getLogger(__name__)

MODEL_FILENAME = "trained.pkl"
METADATA_FILENAME = "metadata.json"

MINIMUM_TRAINING_HOURS = 60
MINUTES_PER_HOUR = 60


class Forecaster:
    """Trains and predicts the energy produced per interval, in Wh.

    There is exactly one model. The former power model trained on identical
    features and, at hourly resolution, produced the same number in a different
    unit — on the reference dataset the two were less than a percent apart.
    """

    #: Splits used to carve a holdout out of the training data for the metrics
    #: in the model metadata. The last split's test fold is the most recent
    #: data, which is what a forecast is judged on.
    METRICS_SPLITS = 5

    def __init__(
        self,
        location: Location,
        config: ForecasterConfig,
    ) -> None:
        self.location = location
        self.config = config
        self.enable_hyperparameter_tuning = config.hyperparametertuning
        self.interval_minutes = config.interval_minutes
        self.model_pipeline: Pipeline | None = None
        self.metadata: ModelMetadata | None = None
        self.hyperparameters: dict[str, Any] | None = None
        self.hyperparameters_tuned_at: datetime | None = None
        self.training_completed: Event = Event()
        self.cache_size_limit_bytes = config.cache_size_limit_mb * 1024 * 1024

        self.memory: Memory | None = (
            Memory(config.cachingdir, verbose=0) if config.is_caching_enabled else None
        )

    @property
    def minimum_training_rows(self) -> int:
        return ceil(MINIMUM_TRAINING_HOURS * MINUTES_PER_HOUR / self.interval_minutes)

    def train(self, data: DataFrame, hyperparametertuning: bool | None = None) -> None:
        """Fit a model on `data`, searching for hyperparameters or reusing them.

        `hyperparametertuning` decides for this run alone: `None` follows
        `enable_hyperparameter_tuning`, `True` searches, `False` skips the
        search and fits with the parameters the last search found. See
        ADR 0004.
        """
        tuning = (
            self.enable_hyperparameter_tuning
            if hyperparametertuning is None
            else hyperparametertuning
        )

        data_count = len(data)
        logger.info(
            "Training energy model with %d intervals of %d minutes",
            data_count,
            self.interval_minutes,
        )

        if data_count < self.minimum_training_rows:
            raise InsufficientDataError(
                f"Forecast needs at least {MINIMUM_TRAINING_HOURS} hours of data "
                f"({self.minimum_training_rows} intervals) to start training",
            )

        # TimeSeriesSplit works on positions, so the holdout is only the most
        # recent data if the rows are in chronological order.
        data = data.sort_values(TIME_FEATURE)

        self.training_completed.clear()
        start_time = time.time()
        try:
            y_vector = cast(Series, data[TARGET_FEATURE]).mask(
                self._night_mask(data), 0
            )
            train_index, test_index = self._holdout_split(data)

            pipeline = self._prepare_model_pipeline(data.columns.to_list())

            if tuning:
                # Tuned on the evaluation split's training part only. Searching
                # over the full dataset would pick the parameters with the
                # holdout's help and the metrics below would flatter the model.
                pipeline, hyperparameters = self._hyperparametertuning(
                    data.iloc[train_index], y_vector.iloc[train_index], pipeline
                )
                hyperparameters_tuned_at = datetime.now().astimezone()
            else:
                hyperparameters = self._apply_hyperparameters(pipeline)
                hyperparameters_tuned_at = (
                    self.hyperparameters_tuned_at if hyperparameters else None
                )

            metrics = self._evaluate(
                data, y_vector, (train_index, test_index), pipeline
            )

            # `pipeline` itself is still unfitted: `_evaluate` scored a clone.
            fitted_pipeline = pipeline
            fitted_pipeline.fit(data, y_vector)
            self._cleanup_cache()

            transformed_features = fitted_pipeline.named_steps[
                "preprocessor"
            ].get_feature_names_out()
            logger.debug(
                "Transformed features (%d): %s",
                len(transformed_features),
                ", ".join(transformed_features),
            )

            selected_features = fitted_pipeline.named_steps[
                "feature_selector"
            ].important_features_
            logger.info(
                "Selected features (%d): %s",
                len(selected_features),
                ", ".join(selected_features),
            )

            # Published only once everything succeeded: a failed retrain leaves
            # the previously trained model in place rather than replacing it
            # with one that never finished fitting.
            self.model_pipeline = fitted_pipeline
            self.hyperparameters = hyperparameters
            self.hyperparameters_tuned_at = hyperparameters_tuned_at
            self.metadata = ModelMetadata.create(
                location=self.location,
                config=self.config,
                training_rows=data_count,
                selected_features=list(selected_features),
                metrics=metrics,
                hyperparameters=hyperparameters,
                hyperparameters_tuned_at=hyperparameters_tuned_at,
            )
        finally:
            # Waiters must be released even when training failed, or every
            # later predict() blocks forever on a model that will never come.
            self.training_completed.set()

        logger.info(
            "Holdout metrics: MAE %.2f Wh, RMSE %.2f Wh, R² %.4f",
            metrics.mae,
            metrics.rmse,
            metrics.r2,
        )
        logger.info("Training execution time: %.2f seconds", time.time() - start_time)

    def _holdout_split(self, data: DataFrame) -> tuple[NDArray, NDArray]:
        splitter = TimeSeriesSplit(n_splits=self.METRICS_SPLITS)
        return list(splitter.split(data))[-1]

    def _evaluate(
        self,
        data: DataFrame,
        y_vector: Series,
        split: tuple[NDArray, NDArray],
        pipeline: Pipeline,
    ) -> ModelMetrics:
        """Score a copy of the pipeline on the most recent time-series split.

        A copy, because the model that is kept has to see all of the data —
        including the holdout, which is the freshest and therefore the most
        relevant part of it.
        """
        train_index, test_index = split

        evaluation_pipeline = cast(Pipeline, clone(pipeline))
        evaluation_pipeline.fit(data.iloc[train_index], y_vector.iloc[train_index])

        test_data = data.iloc[test_index]
        predicted = self._as_published(
            evaluation_pipeline.predict(test_data), test_data
        )
        actual = y_vector.iloc[test_index].to_numpy()

        return ModelMetrics(
            mae=float(mean_absolute_error(actual, predicted)),
            rmse=float(mean_squared_error(actual, predicted) ** 0.5),
            r2=float(r2_score(actual, predicted)),
        )

    def _prepare_model_pipeline(
        self, x_vector_columns: list[str], n_repeats: int = 10
    ) -> Pipeline:
        base_estimator = HistGradientBoostingRegressor(
            random_state=42,
            categorical_features="from_dtype",
            learning_rate=0.1,
        )

        return Pipeline(
            steps=[
                ("preprocessor", self._prepare_preprocessor(x_vector_columns)),
                (
                    "feature_selector",
                    PFISelector(estimator=clone(base_estimator), n_repeats=n_repeats),
                ),
                ("model", clone(base_estimator)),
            ],
            memory=self.memory,
        )

    def _prepare_preprocessor(self, x_vector_columns: list[str]) -> ColumnTransformer:
        ct = ColumnTransformer(
            transformers=[
                (
                    "cyc",
                    CyclicalEncoder(**CYCLICAL_FEATURES),
                    self._extract_used_columns(CYCLICAL_FEATURES, x_vector_columns),
                ),
                (
                    "num",
                    "passthrough",
                    self._extract_used_columns(NUMERIC_FEATURES, x_vector_columns),
                ),
                (
                    "time",
                    TimeEncoder(),
                    [TIME_FEATURE],
                ),
                (
                    "sun",
                    SunEncoder(
                        self.location.latitude,
                        self.location.longitude,
                        self.location.timezone,
                        self.interval_minutes,
                    ),
                    [TIME_FEATURE],
                ),
                (
                    "cat",
                    CategoricalEncoder(),
                    self._extract_used_columns(CATEGORICAL_FEATURES, x_vector_columns),
                ),
            ],
            remainder="drop",
        )
        ct.set_output(transform="pandas")
        return ct

    def _apply_hyperparameters(self, pipeline: Pipeline) -> dict[str, Any] | None:
        """Set the parameters the last search found on a fresh pipeline.

        Returns what was applied, or `None` when there is nothing to apply or
        the pipeline no longer accepts it. A parameter grid that changed
        between releases leaves stale keys behind, and those must degrade into
        a run with the defaults rather than into a failed training — see
        ADR 0004.
        """
        if not self.hyperparameters:
            return None

        try:
            pipeline.set_params(**self.hyperparameters)
        except ValueError:
            logger.warning(
                "Dropping stored hyperparameters the pipeline no longer "
                "accepts (%s), training with the defaults instead",
                ", ".join(sorted(self.hyperparameters)),
            )
            return None

        logger.info("Training with stored hyperparameters: %s", self.hyperparameters)
        return self.hyperparameters

    def _hyperparametertuning(
        self,
        data: DataFrame,
        y_vector: Series,
        pipeline: Pipeline,
    ) -> tuple[Pipeline, dict[str, Any]]:
        param_grid = {
            "model__max_iter": [100, 200, 300],
            "model__max_depth": [None, 5, 10],
            "model__learning_rate": [0.01, 0.1],
        }

        # Successive halving instead of an exhaustive grid: weak candidates are
        # eliminated on a small slice of the data before the expensive full-size
        # fits, which on hourly data include PFISelector's own permutation
        # importance per candidate. random_state fixes which rows each rung
        # sees, so the search is reproducible like the rest of the pipeline.
        grid_search = HalvingGridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            # HalvingGridSearchCV's own __init__ declares cv=5 with no type
            # annotation, unlike GridSearchCV's cv=None; pyright infers "int"
            # from that default even though a splitter is valid at runtime.
            cv=TimeSeriesSplit(n_splits=2),  # pyright: ignore[reportArgumentType]
            scoring="neg_mean_squared_error",
            random_state=42,
        )
        grid_search.fit(data, y_vector)

        logger.info("Training with best parameters: %s", grid_search.best_params_)
        logger.info("Training with best score: %s", grid_search.best_score_)

        return (
            cast(Pipeline, clone(grid_search.best_estimator_)),
            dict(grid_search.best_params_),
        )

    def _cleanup_cache(self) -> None:
        if self.memory is None:
            return

        self.memory.reduce_size(bytes_limit=self.cache_size_limit_bytes)

    @staticmethod
    def _extract_used_columns(
        typed_features: list[str] | dict[str, int], x_vector_columns: list[str]
    ) -> list[str]:
        return [col for col in typed_features if col in x_vector_columns]

    @staticmethod
    def prepare_value(value: float | int) -> int:
        """Round a raw prediction to the published Wh value, clamped at zero.

        A negative production is not a forecast, it is the model extrapolating
        past the edge of its training data at night.
        """
        if value <= 0:
            return 0

        return int(round(value))

    def _night_mask(self, data: DataFrame) -> NDArray:
        return night_mask(
            cast(Series, data[TIME_FEATURE]), self.location, self.interval_minutes
        )

    def _as_published(self, predictions: NDArray, data: DataFrame) -> NDArray:
        """Round and clamp raw predictions, and publish 0 for night intervals."""
        published = Series(predictions).apply(self.prepare_value).to_numpy()
        return where(self._night_mask(data), 0, published)

    @property
    def is_trained(self) -> bool:
        return self.model_pipeline is not None

    async def predict(self, new_data: DataFrame) -> DataFrame:
        if self.model_pipeline is None:
            raise ModelNotTrainedError("The model has not been trained yet.")

        data_for_prediction = new_data.copy()

        await self.training_completed.wait()

        predictions = self.model_pipeline.predict(data_for_prediction)
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        data_for_prediction[TARGET_FEATURE] = Series(
            self._as_published(predictions, data_for_prediction),
            index=data_for_prediction.index,
        )

        return data_for_prediction

    def save(self, directory: Path) -> None:
        """Persist model and metadata into an existing directory.

        The only filesystem access in the library, and only ever below a path
        the caller passed in.
        """
        if self.model_pipeline is None or self.metadata is None:
            raise ModelNotTrainedError("There is no trained model to save.")

        directory.mkdir(parents=True, exist_ok=True)

        # Written aside and moved into place, so an interrupted save leaves the
        # previous pair intact instead of a half-written model next to metadata
        # describing a different one.
        staged_model = directory / f"{MODEL_FILENAME}.tmp"
        staged_metadata = directory / f"{METADATA_FILENAME}.tmp"
        try:
            dump(self.model_pipeline, staged_model)
            staged_metadata.write_text(self.metadata.model_dump_json(indent=2))

            replace(staged_model, directory / MODEL_FILENAME)
            replace(staged_metadata, directory / METADATA_FILENAME)
        finally:
            staged_model.unlink(missing_ok=True)
            staged_metadata.unlink(missing_ok=True)

        logger.info("Saved trained model to %s", directory)

    @classmethod
    def load(
        cls, directory: Path, location: Location, config: ForecasterConfig
    ) -> "Forecaster":
        """Restore a model, or refuse to.

        Raises `ModelNotTrainedError` when there is nothing to load and
        `SchemaMismatchError` when what is there cannot be trusted — a
        different setup, or metadata this version cannot read at all. Both mean
        the same thing to a caller (train from scratch), which is why an
        unreadable sidecar is reported as a mismatch rather than as a raw
        JSON or validation error: a caller that catches the two documented
        errors to retrain must not crash on a file from another version.
        """
        model_path = directory / MODEL_FILENAME
        metadata_path = directory / METADATA_FILENAME

        if not model_path.is_file() or not metadata_path.is_file():
            raise ModelNotTrainedError(f"No persisted model found in {directory}")

        try:
            metadata = ModelMetadata.model_validate(
                json.loads(metadata_path.read_text()),
            )
        except (JSONDecodeError, ValidationError, UnicodeDecodeError) as error:
            raise SchemaMismatchError(
                f"Model metadata in {directory} is unreadable and the model "
                f"has to be retrained: {error}"
            ) from error

        metadata.raise_on_mismatch(location, config)

        forecaster = cls(location, config)
        try:
            forecaster.model_pipeline = cast(Pipeline, load(model_path))
        except Exception as error:
            raise SchemaMismatchError(
                f"Persisted model in {directory} could not be loaded and has "
                f"to be retrained: {error}"
            ) from error

        forecaster.metadata = metadata
        forecaster.hyperparameters = metadata.hyperparameters or None
        forecaster.hyperparameters_tuned_at = metadata.hyperparameters_tuned_at
        forecaster.training_completed.set()

        logger.info(
            "Loaded model trained at %s from %s", metadata.trained_at, directory
        )

        return forecaster


class PFISelector(BaseEstimator, TransformerMixin):
    """Keeps the features whose permutation measurably hurts the model.

    Importance is measured on the most recent tenth of the rows, so **callers
    must pass them in chronological order** — `Forecaster.train` sorts before
    fitting. A feature is kept when its mean importance clears `n_std`
    standard deviations of the permutation repeats, and the `sin`/`cos` halves
    of one cyclical encoding are always kept or dropped together.

    The measurements behind all three rules are in
    `docs/adr/0001-feature-selection-threshold.md` and
    `docs/adr/0002-noise-aware-chronological-feature-selection.md`.
    """

    #: Fraction of the rows held back to measure importance on.
    TEST_FRACTION = 0.1

    def __init__(self, estimator, n_repeats=10, n_std=1.0):
        self.estimator = estimator
        self.n_repeats = n_repeats
        self.n_std = n_std
        self.important_features_: list[str] | None = None
        self.important_indices_: list[bool] | None = None

    def fit(self, x_vector: DataFrame, y_vector=None) -> "PFISelector":
        columns = x_vector.columns.to_list()
        cut = self._holdout_start(len(x_vector))

        x_train, x_test = x_vector.iloc[:cut], x_vector.iloc[cut:]
        y_train, y_test = self._split_target(y_vector, cut)

        fittable = x_train.notna().any().to_numpy()
        fittable_columns = [col for col, ok in zip(columns, fittable) if ok]

        self.estimator_ = self.estimator.fit(x_train.loc[:, fittable_columns], y_train)
        results = permutation_importance(
            self.estimator_,
            x_test.loc[:, fittable_columns],
            y_test,
            n_repeats=self.n_repeats,
            random_state=42,
            n_jobs=-1,
        )

        self.feature_importances_ = zeros(len(columns))
        self.feature_importances_[fittable] = cast(NDArray, results["importances_mean"])
        self.feature_importances_std_ = zeros(len(columns))
        self.feature_importances_std_[fittable] = cast(
            NDArray, results["importances_std"]
        )

        selected = (
            self.feature_importances_ - self.n_std * self.feature_importances_std_
        ) > 0
        selected = self._keep_cyclical_pairs_together(selected, columns) & fittable

        if not selected.any():
            # Nothing helped measurably. Keeping every fittable column is the
            # safe read of that: it means the importance estimate is
            # uninformative, not that the features are.
            selected = fittable.copy()

        important_indices = cast(list[bool], selected.tolist())
        self.important_indices_ = important_indices
        self.important_features_ = [
            col for col, keep in zip(columns, important_indices) if keep
        ]
        return self

    @classmethod
    def _holdout_start(cls, rows: int) -> int:
        """Position the importance holdout starts at, always leaving both
        sides non-empty."""
        holdout = min(max(1, int(rows * cls.TEST_FRACTION)), rows - 1)
        return rows - holdout

    @staticmethod
    def _split_target(y_vector, cut: int):
        if hasattr(y_vector, "iloc"):
            return y_vector.iloc[:cut], y_vector.iloc[cut:]
        return y_vector[:cut], y_vector[cut:]

    @staticmethod
    def _keep_cyclical_pairs_together(selected: NDArray, columns: list[str]) -> NDArray:
        """Promote both halves of a `sin`/`cos` pair when either one is kept.

        A `cos` without its `sin` is ambiguous: it cannot tell morning from
        afternoon, nor east from west.
        """
        selected = selected.copy()

        pairs: dict[str, list[int]] = {}
        for index, column in enumerate(columns):
            if column.endswith("_sin") or column.endswith("_cos"):
                pairs.setdefault(column[:-4], []).append(index)

        for members in pairs.values():
            if any(selected[index] for index in members):
                for index in members:
                    selected[index] = True

        return selected

    def transform(self, x_vector: DataFrame) -> DataFrame:
        if self.important_features_ is None:
            raise RuntimeError("PFISelector has not been fitted yet.")
        return cast(DataFrame, x_vector.loc[:, self.important_features_])

    def get_support(self, *_) -> list[bool]:
        if self.important_indices_ is None:
            raise RuntimeError("PFISelector has not been fitted yet.")
        return self.important_indices_
