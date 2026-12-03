import time
from unittest.mock import MagicMock, patch

import pytest

from ouranos_ml.features.plutus.forecast.generator import HorizonError
from ouranos_ml.features.plutus.forecast.quantile_mlp import QuantileMlpGenerator
from ouranos_ml.features.plutus.forecast.schemas import MAX_FORECAST_SEQUENCES
from ouranos_ml.shared.domain.plutus.forecast_point import PlutusForecastPoint
from tests.conftest import TORCH_AVAILABLE
from tests.ouranos_ml.shared.factories.forecast_factories import make_sequence

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="real torch is not installed")

if TORCH_AVAILABLE:
    import torch

    from ouranos_ml.shared.inference.harness import Harness
    from ouranos_ml.shared.inference.model import FIELDS, Model

QUANTILE_MLP = "ouranos_ml.features.plutus.forecast.quantile_mlp"
_PARAMS = {
    "architecture": "quantile_mlp",
    "sequence_length": 30,
    "prediction_horizon": 7,
    "feature_fields": ["average_price", "min_price", "max_price", "volume"],
    "quantiles": [0.1, 0.5, 0.9],
    "hidden_size": 8,
    "members": 2,
    "dropout": 0.0,
}


def _generator(model: "torch.nn.Module", horizon: int = 7) -> QuantileMlpGenerator:
    """Build a 30-point QuantileMlpGenerator around ``model`` on the CPU, skipping artifact loading via __new__."""
    generator = QuantileMlpGenerator.__new__(QuantileMlpGenerator)
    generator.harness = MagicMock(model=model, device=torch.device("cpu"))
    generator.sequence_length = 30
    generator.horizon = horizon
    return generator


def _constant_model(offsets: list[float], spread: float = 0.0) -> MagicMock:
    """A model whose p50 offset of each field is ``offsets`` on every day, with p10/p90 ``spread`` either side."""
    model = MagicMock()

    def forward(windows: "torch.Tensor") -> "torch.Tensor":
        median = torch.tensor(offsets, dtype=torch.float64).expand(windows.shape[0], 7, len(offsets))
        return torch.stack((median - spread, median, median + spread), dim=-1)

    model.side_effect = forward
    return model


def _tiny_model() -> "Model":
    """A small, randomly initialised forecasting model in eval mode."""
    torch.manual_seed(0)
    return Model(horizon=7, hidden_size=8, members=2, dropout=0.0).eval()


def _uniform_sequence(price: float, volume: float) -> list[PlutusForecastPoint]:
    """A 30-point sequence whose prices all equal ``price``."""
    return [PlutusForecastPoint(average_price=price, min_price=price, max_price=price, volume=volume)] * 30


def test_quantile_mlp_generator_forecast_when_offsets_predicted_should_decode_them_against_the_window():
    # Arrange
    generator = _generator(_constant_model([0.1, -0.1, 0.2, 0.5]))

    # Act
    (result,) = generator.forecast([_uniform_sequence(100.0, volume=99.0)], 1)

    # Assert
    # Prices are relative to the last average price, volume to the window's mean log1p(volume) (here log 100).
    (point,) = result
    assert point.average_price == pytest.approx(100.0 * torch.tensor(0.1).exp().item())
    assert point.min_price == pytest.approx(100.0 * torch.tensor(-0.1).exp().item())
    assert point.max_price == pytest.approx(100.0 * torch.tensor(0.2).exp().item())
    assert point.volume == pytest.approx(100.0 * torch.tensor(0.5).exp().item() - 1.0)


def test_quantile_mlp_generator_forecast_when_fewer_days_requested_should_return_that_prefix_of_the_horizon():
    # Arrange
    generator = _generator(_tiny_model())
    sequences = [make_sequence(30), make_sequence(30)]

    # Act
    short = generator.forecast(sequences, 3)
    full = generator.forecast(sequences, 7)

    # Assert
    assert [len(points) for points in short] == [3, 3]
    assert short == [points[:3] for points in full]


def test_quantile_mlp_generator_forecast_when_more_days_than_the_horizon_should_raise_horizon_error():
    # Arrange
    generator = _generator(_tiny_model())

    # Act & Assert
    with pytest.raises(HorizonError, match="at most 7 days") as exc_info:
        generator.forecast([make_sequence(30)], 8)
    assert (exc_info.value.requested, exc_info.value.horizon) == (8, 7)


def test_quantile_mlp_generator_forecast_when_real_model_should_return_finite_positive_points():
    # Arrange
    generator = _generator(_tiny_model())

    # Act
    result = generator.forecast([make_sequence(30)], 7)

    # Assert
    for point in result[0]:
        assert point.average_price > 0
        assert point.min_price > 0
        assert point.max_price > 0
        assert point.volume >= 0


def test_quantile_mlp_generator_forecast_when_prices_zero_should_not_produce_nan():
    # Arrange
    generator = _generator(_tiny_model())

    # Act
    result = generator.forecast([_uniform_sequence(0.0, volume=0.0)], 1)

    # Assert
    point = result[0][0]
    assert all(value == value for value in point.model_dump().values())


def test_quantile_mlp_generator_forecast_bands_when_spread_predicted_should_return_p10_p50_p90():
    # Arrange
    generator = _generator(_constant_model([0.0, 0.0, 0.0, 0.0], spread=0.1))

    # Act
    (bands,) = generator.forecast_bands([_uniform_sequence(100.0, volume=99.0)], 2, samples=10)

    # Assert
    assert len(bands) == 2
    band = bands[0]
    assert band.median.average_price == pytest.approx(100.0)
    assert band.lower.average_price == pytest.approx(100.0 * torch.tensor(-0.1).exp().item())
    assert band.upper.average_price == pytest.approx(100.0 * torch.tensor(0.1).exp().item())


def test_quantile_mlp_generator_forecast_bands_when_real_model_should_order_each_field():
    # Arrange
    generator = _generator(_tiny_model())

    # Act
    (bands,) = generator.forecast_bands([make_sequence(30)], 7, samples=10)

    # Assert
    for band in bands:
        for field in FIELDS:
            assert getattr(band.lower, field) <= getattr(band.median, field) <= getattr(band.upper, field)


def test_quantile_mlp_generator_forecast_bands_median_when_compared_with_forecast_should_match():
    # Arrange
    generator = _generator(_tiny_model())
    sequences = [make_sequence(30)]

    # Act
    bands = generator.forecast_bands(sequences, 4, samples=10)
    points = generator.forecast(sequences, 4)

    # Assert
    assert [[band.median for band in row] for row in bands] == points


def test_quantile_mlp_generator_forecast_when_max_request_size_should_finish_within_seconds():
    # Arrange
    generator = _generator(_tiny_model())
    sequences = [make_sequence(30)] * MAX_FORECAST_SEQUENCES

    # Act
    start = time.perf_counter()
    result = generator.forecast(sequences, 7)
    elapsed = time.perf_counter() - start

    # Assert
    assert len(result) == MAX_FORECAST_SEQUENCES
    assert elapsed < 10


def test_quantile_mlp_generator_init_when_artifact_valid_should_load_model(tmp_path):
    # Arrange
    model = _tiny_model()
    torch.save(model.state_dict(), tmp_path / "model.pth")

    # Act
    with patch(f"{QUANTILE_MLP}.Harness", side_effect=lambda m: Harness(m, device=torch.device("cpu"))):
        generator = QuantileMlpGenerator(_PARAMS, tmp_path)

    # Assert
    assert (generator.sequence_length, generator.horizon) == (30, 7)
    loaded = generator.harness.model.cpu().state_dict()
    assert all(torch.equal(loaded[key], value) for key, value in model.state_dict().items())
    assert not generator.harness.model.training
