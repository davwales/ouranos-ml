import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ouranos_ml.features.plutus.forecast.generator import (
    ForecastGenerator,
    SampleLimitError,
    to_bands,
    to_points,
    to_windows,
)
from ouranos_ml.features.plutus.forecast.schemas import MAX_FORECAST_SEQUENCES, ForecastBand
from ouranos_ml.shared.domain.plutus.forecast_point import PlutusForecastPoint
from ouranos_ml.shared.inference.harness import Harness
from ouranos_ml.shared.inference.lstm_model import LstmModel
from ouranos_ml.shared.inference.model import FIELDS, QUANTILES

# Each sequence is forecast once per sample; bounding the total bounds a sampled request's GPU time.
MAX_SAMPLED_SEQUENCES = 10_000


class LstmGenerator(ForecastGenerator):
    """Serves ``lstm`` artifacts (v1): predicts one day at a time and rolls each prediction into the window.

    There is no horizon limit. Bands are percentiles of Monte Carlo dropout trajectories.
    """

    def __init__(self, params: dict[str, Any], model_dir: Path) -> None:
        self.sequence_length = params["sequence_length"]
        self.horizon = None
        model = LstmModel(
            input_size=len(FIELDS),
            output_size=len(FIELDS),
            hidden_size=params["hidden_size"],
            prediction_horizon=params.get("prediction_horizon", 1),
            num_layers=params["num_layers"],
            dropout=params["dropout"],
        )
        self.harness = Harness(model)
        self.harness.load_model(str(model_dir / "model.pth"))
        self.harness.model.eval()
        # A copy left in training mode keeps dropout active (the model has no batch norm). It is a copy because
        # switching the shared model's mode would leak into concurrent requests.
        self._sampling_model = copy.deepcopy(self.harness.model).train()

    def _forecast(
        self, sequences: list[list[PlutusForecastPoint]], num_predictions: int
    ) -> list[list[PlutusForecastPoint]]:
        windows = to_windows(sequences, self.harness.device)
        return to_points(self._roll(self.harness.model, windows, num_predictions).numpy())

    def _forecast_bands(
        self, sequences: list[list[PlutusForecastPoint]], num_predictions: int, samples: int
    ) -> list[list[ForecastBand]]:
        """Percentiles of ``samples`` Monte Carlo dropout trajectories per sequence."""
        if samples * len(sequences) > MAX_SAMPLED_SEQUENCES:
            raise SampleLimitError(MAX_SAMPLED_SEQUENCES)
        windows = to_windows(sequences, self.harness.device).repeat(samples, 1, 1)
        # Chunked so GPU memory is bounded by the chunk size, however many samples are drawn. repeat() is sample-major,
        # so the trajectories reshape to (samples, sequences, num_predictions, feature).
        trajectories = torch.cat(
            [
                self._roll(self._sampling_model, chunk, num_predictions)
                for chunk in windows.split(MAX_FORECAST_SEQUENCES)
            ]
        ).view(samples, len(sequences), num_predictions, -1)
        return to_bands(*np.quantile(trajectories.numpy(), QUANTILES, axis=0))

    @staticmethod
    def _roll(model: torch.nn.Module, windows: torch.Tensor, num_predictions: int) -> torch.Tensor:
        """Predicts one step at a time, sliding each prediction into its window.

        Every step is one forward pass over the whole batch. Windows are max-scaled per sequence and feature before
        each step, as in training. Only the first step of the model's horizon is used.
        """
        batch_size, _, feature_count = windows.shape
        predictions = windows.new_empty((batch_size, num_predictions, feature_count))
        with torch.inference_mode():
            for step in range(num_predictions):
                scales = windows.amax(dim=1, keepdim=True).clamp_min(1e-8)
                next_points = model((windows / scales).float())[:, :1, :] * scales
                predictions[:, step] = next_points[:, 0]
                windows = torch.cat((windows[:, 1:], next_points), dim=1)
        return predictions.cpu()
