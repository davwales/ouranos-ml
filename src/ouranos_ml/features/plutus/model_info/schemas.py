from typing import Any

from ouranos_ml.shared.domain.core.base_schema import BaseSchema
from pydantic import Field


class ModelInfoResponse(BaseSchema):
    """What a client needs to know to call ``/plutus/forecast`` with a model, and how the model scored in training."""

    model: str
    architecture: str
    sequence_length: int = Field(description="Points every input sequence must have.")
    feature_fields: list[str] = Field(description="The fields of a point the model reads, in order.")
    prediction_horizon: int | None = Field(
        description="The most days one request may forecast; null when the model has no limit."
    )
    metrics: dict[str, Any] | None = Field(
        description="The training run's metrics.json (training date, data ranges, hold-out scores against the "
        "baselines), as the experiment wrote it; null for artifacts trained before it was recorded."
    )
