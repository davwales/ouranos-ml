from fastapi import APIRouter
from fastapi.exceptions import RequestValidationError

from ouranos_ml.features.plutus.forecast.generator import HorizonError, SampleLimitError, SequenceLengthError
from ouranos_ml.features.plutus.forecast.schemas import ForecastBand, ForecastRequest
from ouranos_ml.features.plutus.forecast.service import forecast_bands, forecast_points
from ouranos_ml.shared.domain.plutus.forecast_point import PlutusForecastPoint


def _forecast(request: ForecastRequest) -> list[list[PlutusForecastPoint]] | list[list[ForecastBand]]:
    """Predicts future datapoints given a sequence of prior Plutus datapoints.
    Predictions are made with ``model`` (default: the configured model, v2). With ``samples`` set, each prediction is a
    p10/p50/p90 band instead of a point.

    Raises:
        RequestValidationError: A sequence does not match the model's sequence length, ``num_predictions`` exceeds
            its horizon, or ``samples`` exceeds its sampling budget (rendered as FastAPI's 422).
    """
    try:
        if request.samples is None:
            return forecast_points(request.points, request.num_predictions, request.model)
        return forecast_bands(request.points, request.num_predictions, request.samples, request.model)
    except SequenceLengthError as exc:
        # The expected length lives in the model's params.json, so it can only be checked once the model is loaded.
        raise RequestValidationError(
            [
                {
                    "type": "value_error",
                    "loc": ("body", "points", i),
                    "msg": f"Sequence must have exactly {exc.expected_length} points",
                    "input": len(request.points[i]),
                }
                for i in exc.invalid_indices
            ]
        ) from exc
    except HorizonError as exc:
        raise RequestValidationError(
            [
                {
                    "type": "less_than_equal",
                    "loc": ("body", "num_predictions"),
                    "msg": f"Input should be less than or equal to {exc.horizon}",
                    "input": exc.requested,
                    "ctx": {"le": exc.horizon},
                }
            ]
        ) from exc
    except SampleLimitError as exc:
        raise RequestValidationError(
            [{"type": "value_error", "loc": ("body", "samples"), "msg": str(exc), "input": request.samples}]
        ) from exc


def register(router: APIRouter) -> None:
    """Register Plutus forecasting endpoints on the provided router."""
    router.post("/forecast")(_forecast)
