from typing import Annotated

from fastapi import APIRouter, HTTPException, Query

from ouranos_ml.features.plutus.forecast.schemas import ForecastModel
from ouranos_ml.features.plutus.model_info.schemas import ModelInfoResponse
from ouranos_ml.features.plutus.model_info.service import handle


def _model_info(
    model: Annotated[
        ForecastModel | None,
        Query(description="The model to describe. Defaults to the service's configured model (the latest, v2)."),
    ] = None,
) -> ModelInfoResponse:
    """Describes a forecast model: the input it expects, its horizon, and the metrics its training run recorded."""
    try:
        return handle(model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Plutus model artifacts not found") from exc


def register(router: APIRouter) -> None:
    """Register the Plutus model info endpoint on the provided router."""
    router.get("/model")(_model_info)
