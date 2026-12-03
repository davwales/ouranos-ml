"""Tests for ouranos_ml.shared.inference.lstm_model."""

import copy

import pytest

from tests.conftest import TORCH_AVAILABLE

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="real torch is not installed")

if TORCH_AVAILABLE:
    import torch

    from ouranos_ml.shared.inference.lstm_model import LstmModel


@pytest.fixture
def model() -> "LstmModel":
    """Build a tiny CPU model for shape tests."""
    return LstmModel(input_size=2, hidden_size=4, prediction_horizon=1, output_size=2, num_layers=1, dropout=0.0)


def test_lstm_model_when_forward_called_should_return_expected_shape(model):
    # Arrange
    batch = torch.randn(4, 5, 2)

    # Act
    output = model(batch)

    # Assert
    assert output.shape == (4, 1, 2)


def test_lstm_model_when_horizon_longer_should_return_one_row_per_step():
    # Arrange
    model = LstmModel(input_size=4, hidden_size=4, prediction_horizon=3, output_size=4, num_layers=1, dropout=0.0)

    # Act
    output = model(torch.randn(2, 30, 4))

    # Assert
    assert output.shape == (2, 3, 4)


def test_lstm_model_when_deep_copied_should_match_the_original(model):
    # Arrange
    batch = torch.randn(3, 30, 2)
    clone = copy.deepcopy(model)

    # Act
    with torch.no_grad():
        original, copied = model(batch), clone(batch)

    # Assert
    assert torch.equal(original, copied)
