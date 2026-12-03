"""Tests for ouranos_ml.shared.inference.model."""

import pytest

from tests.conftest import TORCH_AVAILABLE

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="real torch is not installed")

if TORCH_AVAILABLE:
    import torch

    from ouranos_ml.shared.inference.model import (
        FEATURE_COUNT,
        FIELDS,
        QUANTILES,
        SEQUENCE_LENGTH,
        Model,
        to_levels,
        to_offsets,
        window_features,
    )


def _windows(batch: int = 4, seed: int = 0) -> "torch.Tensor":
    """Random-walk windows of average, min, max price and volume, float64 like the service sends."""
    generator = torch.Generator().manual_seed(seed)
    average = 100 * torch.exp(torch.cumsum(torch.randn(batch, SEQUENCE_LENGTH, generator=generator) * 0.02, dim=1))
    low = average * (1 - 0.03 * torch.rand(batch, SEQUENCE_LENGTH, generator=generator))
    high = average * (1 + 0.03 * torch.rand(batch, SEQUENCE_LENGTH, generator=generator))
    volume = 1000 * torch.rand(batch, SEQUENCE_LENGTH, generator=generator) + 1
    return torch.stack((average, low, high, volume), dim=-1).double()


def test_window_features_when_called_should_return_one_finite_row_per_window():
    # Act
    features = window_features(_windows())

    # Assert
    assert features.shape == (4, FEATURE_COUNT)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()


def test_window_features_when_prices_rescaled_should_only_change_the_level_features():
    # Arrange
    windows = _windows()
    rescaled = windows.clone()
    rescaled[..., :3] *= 1000

    # Act
    original, scaled = window_features(windows), window_features(rescaled)

    # Assert
    # Everything but the last two features (log median traded value, log price) is a ratio within the window.
    assert torch.allclose(original[:, :-2], scaled[:, :-2], atol=1e-5)
    assert not torch.allclose(original[:, -2:], scaled[:, -2:])


def test_window_features_when_prices_flat_should_not_produce_nan():
    # Arrange
    windows = torch.ones(2, SEQUENCE_LENGTH, len(FIELDS), dtype=torch.float64)

    # Act
    features = window_features(windows)

    # Assert
    assert torch.isfinite(features).all()


def test_to_levels_when_given_offsets_of_values_should_round_trip():
    # Arrange
    windows = _windows()
    future = _windows(seed=1)[:, :7]

    # Act
    offsets = to_offsets(windows, future)
    levels = to_levels(windows, offsets[..., None].expand(-1, -1, -1, len(QUANTILES)))

    # Assert
    assert torch.allclose(levels[..., 1], future)


def test_to_offsets_when_value_missing_should_stay_nan():
    # Arrange
    windows = _windows(batch=1)
    future = _windows(batch=1, seed=1)[:, :2].clone()
    future[0, 1] = float("nan")

    # Act
    offsets = to_offsets(windows, future)

    # Assert
    assert torch.isnan(offsets[0, 1]).all()
    assert not torch.isnan(offsets[0, 0]).any()


def test_to_offsets_when_price_unchanged_should_be_zero():
    # Arrange
    windows = _windows(batch=1)
    future = windows[:, -1:].clone()

    # Act
    offsets = to_offsets(windows, future)

    # Assert
    assert offsets[0, 0, 0] == pytest.approx(0.0)


def test_model_when_called_should_return_ordered_quantiles_per_day_and_field():
    # Arrange
    torch.manual_seed(0)
    model = Model(horizon=7, hidden_size=16, members=2, dropout=0.0).eval()

    # Act
    offsets = model(_windows())

    # Assert
    assert offsets.shape == (4, 7, len(FIELDS), len(QUANTILES))
    assert (offsets[..., 0] <= offsets[..., 1]).all()
    assert (offsets[..., 1] <= offsets[..., 2]).all()


def test_model_when_ensemble_should_average_its_members():
    # Arrange
    torch.manual_seed(0)
    model = Model(horizon=3, hidden_size=8, members=2, dropout=0.0).eval()
    first, second = (Model(horizon=3, hidden_size=8, members=1, dropout=0.0).eval() for _ in range(2))
    first.members[0].load_state_dict(model.members[0].state_dict())
    second.members[0].load_state_dict(model.members[1].state_dict())
    windows = _windows()

    # Act
    with torch.no_grad():
        combined, expected = model(windows), (first(windows) + second(windows)) / 2

    # Assert
    assert torch.allclose(combined, expected, atol=1e-6)


def test_model_when_normalization_set_should_store_training_statistics():
    # Arrange
    model = Model(horizon=1, hidden_size=4, members=1)
    features = torch.tensor([[0.0] * FEATURE_COUNT, [2.0] * FEATURE_COUNT])

    # Act
    model.set_normalization(features)

    # Assert
    assert torch.allclose(model.feature_mean, torch.ones(FEATURE_COUNT))
    assert "feature_mean" in model.state_dict()
    assert "feature_std" in model.state_dict()
