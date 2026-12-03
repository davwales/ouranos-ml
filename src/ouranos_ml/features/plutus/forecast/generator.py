from abc import ABC, abstractmethod

import numpy as np
import structlog
import torch

from ouranos_ml.features.plutus.forecast.schemas import ForecastBand
from ouranos_ml.shared.domain.plutus.forecast_point import PlutusForecastPoint
from ouranos_ml.shared.inference.model import FIELDS

logger = structlog.get_logger(__name__)


class SequenceLengthError(ValueError):
    """Raised when one or more sequences do not have the model's expected number of points."""

    def __init__(self, invalid_indices: list[int], expected_length: int) -> None:
        self.invalid_indices = invalid_indices
        self.expected_length = expected_length
        super().__init__(
            f"All sequences must have {expected_length} points. Invalid sequences at indices: {invalid_indices}"
        )


class HorizonError(ValueError):
    """Raised when more predictions are requested than the model's horizon."""

    def __init__(self, requested: int, horizon: int) -> None:
        self.requested = requested
        self.horizon = horizon
        super().__init__(f"The model forecasts at most {horizon} days, {requested} were requested")


class SampleLimitError(ValueError):
    """Raised when a sampled request would run more forward passes than the model allows."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        super().__init__(f"samples × number of sequences must be at most {limit}")


class ForecastGenerator(ABC):
    """A loaded Plutus forecasting model. Each subclass serves one ``architecture`` of ``params.json``.

    The public methods validate the request against the model and then delegate to the architecture.
    """

    sequence_length: int
    horizon: int | None
    """The most days one request may forecast, or ``None`` when the model rolls forward without limit."""

    def forecast(
        self, sequences: list[list[PlutusForecastPoint]], num_predictions: int
    ) -> list[list[PlutusForecastPoint]]:
        """Forecasts the next ``num_predictions`` points of each sequence."""
        self._check(sequences, num_predictions)
        return self._forecast(sequences, num_predictions)

    def forecast_bands(
        self, sequences: list[list[PlutusForecastPoint]], num_predictions: int, samples: int
    ) -> list[list[ForecastBand]]:
        """Forecasts p10/p50/p90 bands for the next ``num_predictions`` points of each sequence."""
        self._check(sequences, num_predictions)
        return self._forecast_bands(sequences, num_predictions, samples)

    @abstractmethod
    def _forecast(
        self, sequences: list[list[PlutusForecastPoint]], num_predictions: int
    ) -> list[list[PlutusForecastPoint]]: ...

    @abstractmethod
    def _forecast_bands(
        self, sequences: list[list[PlutusForecastPoint]], num_predictions: int, samples: int
    ) -> list[list[ForecastBand]]: ...

    def _check(self, sequences: list[list[PlutusForecastPoint]], num_predictions: int) -> None:
        """Validates a request against the model.

        Raises:
            SequenceLengthError: Listing every sequence that isn't ``sequence_length`` points long.
            HorizonError: ``num_predictions`` exceeds the horizon.
        """
        invalid_indices = [i for i, sequence in enumerate(sequences) if len(sequence) != self.sequence_length]
        if invalid_indices:
            logger.warning(
                "invalid forecast sequence lengths",
                invalid_indices=invalid_indices,
                expected_length=self.sequence_length,
            )
            raise SequenceLengthError(invalid_indices, self.sequence_length)
        if self.horizon is not None and num_predictions > self.horizon:
            logger.warning("forecast horizon exceeded", num_predictions=num_predictions, horizon=self.horizon)
            raise HorizonError(num_predictions, self.horizon)


def to_windows(sequences: list[list[PlutusForecastPoint]], device: torch.device) -> torch.Tensor:
    """Converts the sequences to a ``(batch, sequence_length, field)`` float64 tensor in ``FIELDS`` order."""
    values = [[[getattr(point, field) for field in FIELDS] for point in seq] for seq in sequences]
    # float64 keeps the denormalized values exact.
    return torch.tensor(values, dtype=torch.float64, device=device)


def to_points(predictions: np.ndarray) -> list[list[PlutusForecastPoint]]:
    """Maps a ``(batch, num_predictions, field)`` array in ``FIELDS`` order back to points."""
    return [
        [PlutusForecastPoint(**dict(zip(FIELDS, values, strict=True))) for values in sequence]
        for sequence in predictions.tolist()
    ]


def to_bands(lower: np.ndarray, median: np.ndarray, upper: np.ndarray) -> list[list[ForecastBand]]:
    """Zips three ``(batch, num_predictions, field)`` arrays into bands."""
    return [
        [ForecastBand(lower=low, median=mid, upper=high) for low, mid, high in zip(*bands, strict=True)]
        for bands in zip(to_points(lower), to_points(median), to_points(upper), strict=True)
    ]
