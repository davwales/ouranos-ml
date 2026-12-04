import json
from functools import lru_cache
from pathlib import Path

import structlog

from ouranos_ml.features.plutus.model_info.schemas import ModelInfoResponse
from ouranos_ml.shared.domain.core.settings import get_settings

logger = structlog.get_logger(__name__)


def handle(model: str | None = None) -> ModelInfoResponse:
    """Describe ``model``, or the configured model."""
    model_name = model or get_settings().plutus_forecast_model_name
    logger.debug("plutus model info requested", model=model_name)
    return _read_model_info(model_name)


@lru_cache
def _read_model_info(model_name: str) -> ModelInfoResponse:
    """Read the artifact's ``params.json`` and ``metrics.json`` once per process, like the model itself.

    Raises:
        FileNotFoundError: The artifact has no ``params.json``.
    """
    model_dir = Path(get_settings().models_dir) / model_name
    params = json.loads((model_dir / "params.json").read_text())
    metrics_file = model_dir / "metrics.json"
    return ModelInfoResponse(
        model=model_name,
        architecture=params["architecture"],
        sequence_length=params["sequence_length"],
        feature_fields=params["feature_fields"],
        prediction_horizon=params.get("prediction_horizon"),
        metrics=json.loads(metrics_file.read_text()) if metrics_file.exists() else None,
    )
