import json
from collections.abc import Callable, Generator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import structlog

from ouranos_ml.features.plutus.forecast.generator import ForecastGenerator
from ouranos_ml.features.plutus.forecast.lstm import LstmGenerator
from ouranos_ml.features.plutus.forecast.quantile_mlp import QuantileMlpGenerator
from ouranos_ml.features.plutus.forecast.schemas import ForecastBand
from ouranos_ml.shared.domain.core.settings import get_settings
from ouranos_ml.shared.domain.plutus.forecast_point import PlutusForecastPoint
from ouranos_ml.shared.inference.model import FIELDS
from ouranos_ml.shared.telemetry import start_operation

logger = structlog.get_logger(__name__)

_GENERATORS: dict[str, Callable[[dict[str, Any], Path], ForecastGenerator]] = {
    "quantile_mlp": QuantileMlpGenerator,
    "lstm": LstmGenerator,
}
"""Generator per ``params.json`` ``architecture``."""


def load_forecast_generator(model_name: str) -> ForecastGenerator:
    """Loads the artifact in ``models_dir/model_name`` with the generator for its ``architecture``."""
    model_dir = Path(get_settings().models_dir) / model_name
    logger.info("loading forecast model", model_path=str(model_dir))
    params_file = model_dir / "params.json"

    try:
        with open(params_file) as f:
            params = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("forecast model params load failed", model_path=str(params_file), exc_info=exc)
        raise

    architecture = params.get("architecture")
    if architecture not in _GENERATORS:
        logger.error("unsupported forecast model architecture", architecture=architecture)
        raise ValueError(f"architecture must be one of {sorted(_GENERATORS)}, got {architecture!r}")
    if params.get("feature_fields") != list(FIELDS):
        logger.error("invalid forecast feature fields", feature_fields=params.get("feature_fields"))
        raise ValueError(f"feature_fields must be {list(FIELDS)}, got {params.get('feature_fields')}")
    return _GENERATORS[architecture](params, model_dir)


@lru_cache
def get_forecast_generator(model_name: str) -> ForecastGenerator:
    """Load each model once per process.

    The default model is loaded at startup (``ouranos_ml.lifespan``), any other on the first forecast request that
    uses it. A failed load is not cached, so the next call retries. Restart the service to pick up a retrained model.
    """
    with start_operation("plutus.load_model", metric_attributes={"plutus.model": model_name}):
        return load_forecast_generator(model_name)


def forecast_points(
    sequences: list[list[PlutusForecastPoint]], num_predictions: int, model: str | None = None
) -> list[list[PlutusForecastPoint]]:
    """Forecast future points for multiple sequences with ``model``, or the configured model."""
    model_name = model or get_settings().plutus_forecast_model_name
    with _forecast_operation(sequences, num_predictions, model_name):
        return get_forecast_generator(model_name).forecast(sequences, num_predictions)


def forecast_bands(
    sequences: list[list[PlutusForecastPoint]], num_predictions: int, samples: int, model: str | None = None
) -> list[list[ForecastBand]]:
    """Forecast p10/p50/p90 bands for multiple sequences with ``model``, or the configured model."""
    model_name = model or get_settings().plutus_forecast_model_name
    with _forecast_operation(sequences, num_predictions, model_name, samples=samples):
        return get_forecast_generator(model_name).forecast_bands(sequences, num_predictions, samples)


@contextmanager
def _forecast_operation(
    sequences: list[list[PlutusForecastPoint]], num_predictions: int, model_name: str, samples: int | None = None
) -> Generator[None]:
    """Log and trace one forecast request."""
    logger.info(
        "forecast requested",
        model=model_name,
        sequence_count=len(sequences),
        num_predictions=num_predictions,
        samples=samples,
    )
    attributes = {
        "plutus.sequence_count": len(sequences),
        "plutus.num_predictions": num_predictions,
        "plutus.bands": samples is not None,
    }
    if samples is not None:
        attributes["plutus.samples"] = samples
    with start_operation("plutus.forecast", attributes=attributes, metric_attributes={"plutus.model": model_name}):
        yield

    logger.debug(
        "forecast complete",
        sequence_count=len(sequences),
        prediction_count=len(sequences) * num_predictions,
    )
