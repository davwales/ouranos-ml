from pathlib import Path
from typing import Any

import numpy as np
import torch

from ouranos_ml.features.plutus.forecast.generator import ForecastGenerator, to_bands, to_points, to_windows
from ouranos_ml.features.plutus.forecast.schemas import ForecastBand
from ouranos_ml.shared.domain.plutus.forecast_point import PlutusForecastPoint
from ouranos_ml.shared.inference.harness import Harness
from ouranos_ml.shared.inference.model import QUANTILES, Model, to_levels

_MEDIAN = QUANTILES.index(0.5)


class QuantileMlpGenerator(ForecastGenerator):
    """Serves ``quantile_mlp`` artifacts (v2): p10/p50/p90 of each of the next ``horizon`` days, predicted directly.

    A request for fewer days is a prefix of the full horizon, and bands come straight from the quantile heads.
    """

    def __init__(self, params: dict[str, Any], model_dir: Path) -> None:
        self.sequence_length = params["sequence_length"]
        self.horizon = params["prediction_horizon"]
        model = Model(
            horizon=params["prediction_horizon"],
            hidden_size=params["hidden_size"],
            members=params["members"],
            dropout=params["dropout"],
        )
        self.harness = Harness(model)
        self.harness.load_model(str(model_dir / "model.pth"))
        self.harness.model.eval()

    def _forecast(
        self, sequences: list[list[PlutusForecastPoint]], num_predictions: int
    ) -> list[list[PlutusForecastPoint]]:
        """Each point is the day's median."""
        return to_points(self._predict(sequences, num_predictions)[..., _MEDIAN])

    def _forecast_bands(
        self, sequences: list[list[PlutusForecastPoint]], num_predictions: int, samples: int
    ) -> list[list[ForecastBand]]:
        """The quantiles are predicted directly, so ``samples`` is ignored."""
        return to_bands(*np.moveaxis(self._predict(sequences, num_predictions), -1, 0))

    def _predict(self, sequences: list[list[PlutusForecastPoint]], num_predictions: int) -> np.ndarray:
        """Returns ``(sequence, num_predictions, field, quantile)`` levels in ``FIELDS`` and ``QUANTILES`` order."""
        windows = to_windows(sequences, self.harness.device)
        with torch.inference_mode():
            offsets = self.harness.model(windows)[:, :num_predictions]
            return to_levels(windows, offsets).cpu().numpy()
