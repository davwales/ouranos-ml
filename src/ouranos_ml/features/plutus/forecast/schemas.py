from typing import Annotated, Literal

from ouranos_ml.shared.domain.core.base_schema import BaseSchema
from ouranos_ml.shared.domain.plutus.forecast_point import PlutusForecastPoint
from pydantic import Field

# Pantheon batches up to 500 symbols per request (Plutus:Forecasting:BatchSize); keep headroom above that.
MAX_FORECAST_SEQUENCES = 1000
MAX_NUM_PREDICTIONS = 500

ForecastModel = Literal["plutus-forecasting-v1", "plutus-forecasting-v2"]
"""The committed model artifacts a request may select, by directory under ``models/``."""


class ForecastRequest(BaseSchema):
    """Request for predicting future Plutus datapoints."""

    points: list[Annotated[list[PlutusForecastPoint], Field(min_length=1)]] = Field(
        min_length=1, max_length=MAX_FORECAST_SEQUENCES
    )
    num_predictions: int = Field(
        ge=1,
        le=MAX_NUM_PREDICTIONS,
        description="Days to forecast. Requests beyond the model's horizon (7 days for v2, none for v1) fail with a 422.",
    )
    samples: int | None = Field(
        default=None,
        ge=2,
        le=100,
        description="When set, each prediction is a p10/p50/p90 band. v1 draws this many Monte Carlo dropout passes "
        "per sequence (samples × sequences at most 10000); v2 predicts the quantiles directly and ignores the value.",
    )
    model: ForecastModel | None = Field(
        default=None,
        description="The model to forecast with. Defaults to the service's configured model (the latest, v2).",
    )


class ForecastBand(BaseSchema):
    """A banded prediction: the 10th, 50th and 90th percentiles of each field."""

    lower: PlutusForecastPoint
    median: PlutusForecastPoint
    upper: PlutusForecastPoint
