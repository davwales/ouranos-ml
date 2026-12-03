import copy
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from ouranos_ml.features.plutus.forecast.generator import SampleLimitError
from ouranos_ml.features.plutus.forecast.lstm import MAX_SAMPLED_SEQUENCES, LstmGenerator
from ouranos_ml.features.plutus.forecast.schemas import MAX_FORECAST_SEQUENCES, MAX_NUM_PREDICTIONS
from ouranos_ml.shared.domain.plutus.forecast_point import PlutusForecastPoint
from tests.conftest import TORCH_AVAILABLE
from tests.ouranos_ml.shared.factories.forecast_factories import make_sequence

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="real torch is not installed")

if TORCH_AVAILABLE:
    import torch

    from ouranos_ml.shared.inference.harness import Harness
    from ouranos_ml.shared.inference.lstm_model import LstmModel
    from ouranos_ml.shared.inference.model import FIELDS

LSTM = "ouranos_ml.features.plutus.forecast.lstm"
_PARAMS = {
    "architecture": "lstm",
    "sequence_length": 30,
    "feature_fields": ["average_price", "min_price", "max_price", "volume"],
    "hidden_size": 8,
    "num_layers": 2,
    "dropout": 0.2,
}


def _generator(model: "torch.nn.Module", sampling_model: "torch.nn.Module | None" = None) -> LstmGenerator:
    """Build a 30-point LstmGenerator around ``model`` on the CPU, skipping artifact loading via __new__."""
    generator = LstmGenerator.__new__(LstmGenerator)
    generator.harness = MagicMock(model=model, device=torch.device("cpu"))
    generator._sampling_model = sampling_model
    generator.sequence_length = 30
    generator.horizon = None
    return generator


def _constant_model(prediction: list[float]) -> MagicMock:
    """A model that predicts the same normalized point for every window."""
    model = MagicMock()
    model.side_effect = lambda windows: torch.tensor(prediction).expand(windows.shape[0], 1, len(prediction))
    return model


def _tiny_model() -> "LstmModel":
    """A small, randomly initialised v1 model in eval mode."""
    torch.manual_seed(0)
    return LstmModel(input_size=4, hidden_size=8, prediction_horizon=1, output_size=4, num_layers=2, dropout=0.2).eval()


def _uniform_sequence(value: float, volume: float | None = None) -> list[PlutusForecastPoint]:
    """A 30-point sequence whose fields all equal ``value`` (volume optionally overridden)."""
    point = PlutusForecastPoint(
        average_price=value, min_price=value, max_price=value, volume=value if volume is None else volume
    )
    return [point] * 30


def _reference_forecast(model: "LstmModel", windows: np.ndarray, num_predictions: int) -> np.ndarray:
    """The pre-vectorisation algorithm: rescale the window, predict and slide, one step at a time."""
    predictions = []
    for _ in range(num_predictions):
        scales = np.maximum(windows.max(axis=1, keepdims=True), 1e-8)
        with torch.no_grad():
            next_point = model(torch.as_tensor(windows / scales, dtype=torch.float32)).numpy()[:, :1, :] * scales
        predictions.append(next_point)
        windows = np.concatenate((windows[:, 1:], next_point), axis=1)
    return np.concatenate(predictions, axis=1)


def test_lstm_generator_forecast_when_uniform_sequence_should_denormalize_prediction():
    # Arrange
    generator = _generator(_constant_model([2.0, 3.0, 4.0, 5.0]))

    # Act
    result = generator.forecast([_uniform_sequence(10.0)], 1)

    # Assert
    assert result == [[PlutusForecastPoint(average_price=20.0, min_price=30.0, max_price=40.0, volume=50.0)]]


def test_lstm_generator_forecast_when_feature_max_is_zero_should_not_produce_nan():
    # Arrange
    generator = _generator(_constant_model([2.0, 3.0, 4.0, 5.0]))

    # Act
    result = generator.forecast([_uniform_sequence(10.0, volume=0.0)], 1)

    # Assert
    assert result[0][0].average_price == pytest.approx(20.0)
    assert result[0][0].volume == pytest.approx(5.0 * 1e-8)


def test_lstm_generator_forecast_when_multiple_sequences_should_scale_each_sequence_independently():
    # Arrange
    generator = _generator(_constant_model([1.0, 1.0, 1.0, 1.0]))

    # Act
    result = generator.forecast([_uniform_sequence(10.0), _uniform_sequence(100.0)], 2)

    # Assert
    assert [[point.average_price for point in sequence] for sequence in result] == [[10.0, 10.0], [100.0, 100.0]]


def test_lstm_generator_forecast_when_multiple_steps_should_run_one_batched_pass_per_step_over_a_sliding_window():
    # Arrange
    model = _constant_model([2.0, 2.0, 2.0, 2.0])
    generator = _generator(model)

    # Act
    generator.forecast([_uniform_sequence(10.0)] * 3, 2)

    # Assert
    first_windows, second_windows = (call.args[0] for call in model.call_args_list)
    assert first_windows.shape == second_windows.shape == (3, 30, 4)
    # The first prediction (20) became the window's max, so it is the last row and everything before it halves.
    assert torch.equal(second_windows[:, -1], torch.ones(3, 4))
    assert torch.equal(second_windows[:, :-1], torch.full((3, 29, 4), 0.5))


def test_lstm_generator_forecast_when_real_model_should_match_step_by_step_reference():
    # Arrange
    model = _tiny_model()
    generator = _generator(model)
    sequences = [make_sequence(30), _uniform_sequence(250.0, volume=0.0), _uniform_sequence(3.0)]
    windows = np.array([[[getattr(p, field) for field in FIELDS] for p in seq] for seq in sequences])

    # Act
    result = generator.forecast(sequences, 5)

    # Assert
    expected = _reference_forecast(model, windows, 5)
    actual = np.array([[[getattr(p, field) for field in FIELDS] for p in seq] for seq in result])
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_lstm_generator_forecast_when_beyond_a_week_should_roll_without_horizon_limit():
    # Arrange
    generator = _generator(_constant_model([1.0, 1.0, 1.0, 1.0]))

    # Act
    result = generator.forecast([_uniform_sequence(10.0)], 30)

    # Assert
    assert len(result[0]) == 30


def test_lstm_generator_forecast_when_max_request_size_should_finish_within_seconds():
    # Arrange
    generator = _generator(_tiny_model())
    generator.harness = Harness(_tiny_model(), device=torch.device("cpu"))
    sequences = [make_sequence(30)] * MAX_FORECAST_SEQUENCES

    # Act
    start = time.perf_counter()
    result = generator.forecast(sequences, MAX_NUM_PREDICTIONS)
    elapsed = time.perf_counter() - start

    # Assert
    assert len(result) == MAX_FORECAST_SEQUENCES
    assert len(result[0]) == MAX_NUM_PREDICTIONS
    # About 2s locally; the slack is for slower CI runners.
    assert elapsed < 10


def test_lstm_generator_init_should_load_model_and_keep_a_training_mode_copy_for_sampling(tmp_path):
    # Arrange
    model = LstmModel(input_size=4, output_size=4, prediction_horizon=1, hidden_size=8, num_layers=2, dropout=0.2)
    torch.save(model.state_dict(), tmp_path / "model.pth")

    # Act
    with patch(f"{LSTM}.Harness", side_effect=lambda m: Harness(m, device=torch.device("cpu"))):
        generator = LstmGenerator(_PARAMS, tmp_path)

    # Assert
    assert (generator.sequence_length, generator.horizon) == (30, None)
    assert not generator.harness.model.training
    assert generator._sampling_model.training
    assert generator._sampling_model is not generator.harness.model
    for loaded, original, sampling in zip(
        generator.harness.model.parameters(), model.parameters(), generator._sampling_model.parameters(), strict=True
    ):
        assert torch.equal(loaded, original)
        assert torch.equal(loaded, sampling)


def test_lstm_generator_forecast_bands_when_samples_vary_should_return_10th_50th_and_90th_percentiles():
    # Arrange
    sampling_model = MagicMock()
    # Sample i predicts i (normalized), so the 11 samples of a uniform-10 window are 0, 10, ..., 100.
    sampling_model.side_effect = lambda windows: (
        torch.arange(windows.shape[0], dtype=torch.float32).view(-1, 1, 1).expand(-1, 1, 4)
    )
    generator = _generator(_constant_model([1.0] * 4), sampling_model=sampling_model)

    # Act
    result = generator.forecast_bands([_uniform_sequence(10.0)], 1, samples=11)

    # Assert
    band = result[0][0]
    assert (band.lower.average_price, band.median.average_price, band.upper.average_price) == pytest.approx(
        (10.0, 50.0, 90.0)
    )


def test_lstm_generator_forecast_bands_when_samples_span_chunks_should_keep_each_sequence_s_samples_together():
    # Arrange
    sampling_model = _constant_model([1.0] * 4)
    generator = _generator(_constant_model([2.0] * 4), sampling_model=sampling_model)

    # Act
    with patch(f"{LSTM}.MAX_FORECAST_SEQUENCES", 4):
        result = generator.forecast_bands([_uniform_sequence(10.0), _uniform_sequence(100.0)], 2, samples=3)

    # Assert
    assert [call.args[0].shape[0] for call in sampling_model.call_args_list] == [4, 4, 2, 2]
    assert [[band.median.average_price for band in sequence] for sequence in result] == [[10.0, 10.0], [100.0, 100.0]]
    assert all(band.lower == band.median == band.upper for sequence in result for band in sequence)


def test_lstm_generator_forecast_bands_when_real_model_should_spread_samples_around_median():
    # Arrange
    model = _tiny_model()
    generator = _generator(model, sampling_model=copy.deepcopy(model).train())

    # Act
    result = generator.forecast_bands([make_sequence(30)], 3, samples=50)

    # Assert
    for band in result[0]:
        for field in FIELDS:
            assert getattr(band.lower, field) <= getattr(band.median, field) <= getattr(band.upper, field)
    assert any(band.lower != band.upper for band in result[0])


def test_lstm_generator_forecast_bands_when_samples_times_sequences_exceed_max_should_raise_sample_limit_error():
    # Arrange
    sampling_model = _constant_model([1.0] * 4)
    generator = _generator(_constant_model([1.0] * 4), sampling_model=sampling_model)
    sequences = [make_sequence(30)] * (MAX_SAMPLED_SEQUENCES // 100 + 1)

    # Act & Assert
    with pytest.raises(SampleLimitError, match="at most 10000"):
        generator.forecast_bands(sequences, 1, samples=100)
    sampling_model.assert_not_called()
