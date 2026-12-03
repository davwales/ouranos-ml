from unittest.mock import MagicMock

import pytest

from ouranos_ml.features.plutus.forecast.generator import (
    ForecastGenerator,
    HorizonError,
    SampleLimitError,
    SequenceLengthError,
)
from tests.ouranos_ml.shared.factories.forecast_factories import make_forecast_point, make_sequence


class _StubGenerator(ForecastGenerator):
    """A generator whose architecture methods record their calls on mocks."""

    def __init__(self, horizon: int | None = None) -> None:
        self.sequence_length = 30
        self.horizon = horizon
        self.forecast_mock = MagicMock(return_value=[[make_forecast_point()]])
        self.bands_mock = MagicMock(return_value=[[]])

    def _forecast(self, sequences, num_predictions):
        return self.forecast_mock(sequences, num_predictions)

    def _forecast_bands(self, sequences, num_predictions, samples):
        return self.bands_mock(sequences, num_predictions, samples)


def test_forecast_generator_forecast_when_valid_should_delegate_to_architecture():
    # Arrange
    generator = _StubGenerator(horizon=7)
    sequences = [make_sequence(30)]

    # Act
    result = generator.forecast(sequences, 7)

    # Assert
    assert result == [[make_forecast_point()]]
    generator.forecast_mock.assert_called_once_with(sequences, 7)


def test_forecast_generator_forecast_bands_when_valid_should_pass_samples_to_architecture():
    # Arrange
    generator = _StubGenerator()
    sequences = [make_sequence(30)]

    # Act
    generator.forecast_bands(sequences, 3, 20)

    # Assert
    generator.bands_mock.assert_called_once_with(sequences, 3, 20)


def test_forecast_generator_forecast_when_sequence_not_30_points_should_raise_sequence_length_error():
    # Arrange
    generator = _StubGenerator()

    # Act & Assert
    with pytest.raises(SequenceLengthError, match="30 points"):
        generator.forecast([make_sequence(20)], 1)
    generator.forecast_mock.assert_not_called()


def test_forecast_generator_forecast_bands_when_sequence_not_30_points_should_raise_sequence_length_error():
    # Arrange
    generator = _StubGenerator()

    # Act & Assert
    with pytest.raises(SequenceLengthError, match="30 points"):
        generator.forecast_bands([make_sequence(20)], 1, 10)
    generator.bands_mock.assert_not_called()


def test_forecast_generator_forecast_when_some_sequences_invalid_should_report_their_indices():
    # Arrange
    generator = _StubGenerator()
    sequences = [make_sequence(30), make_sequence(20), make_sequence(30), make_sequence(31)]

    # Act
    with pytest.raises(SequenceLengthError) as exc_info:
        generator.forecast(sequences, 1)

    # Assert
    assert exc_info.value.invalid_indices == [1, 3]
    assert exc_info.value.expected_length == 30


@pytest.mark.parametrize("method", ["forecast", "forecast_bands"])
def test_forecast_generator_when_more_days_than_the_horizon_should_raise_horizon_error(method):
    # Arrange
    generator = _StubGenerator(horizon=7)
    args = ([make_sequence(30)], 8) if method == "forecast" else ([make_sequence(30)], 8, 10)

    # Act & Assert
    with pytest.raises(HorizonError, match="at most 7 days") as exc_info:
        getattr(generator, method)(*args)
    assert (exc_info.value.requested, exc_info.value.horizon) == (8, 7)


def test_forecast_generator_when_no_horizon_should_accept_any_number_of_days():
    # Arrange
    generator = _StubGenerator(horizon=None)

    # Act
    generator.forecast([make_sequence(30)], 500)

    # Assert
    generator.forecast_mock.assert_called_once()


def test_sequence_length_error_when_raised_should_be_value_error():
    # Arrange
    error = SequenceLengthError([0], 30)

    # Act
    is_value_error = isinstance(error, ValueError)

    # Assert
    assert is_value_error
    assert str(error) == "All sequences must have 30 points. Invalid sequences at indices: [0]"


def test_sample_limit_error_when_raised_should_name_the_limit():
    # Act
    error = SampleLimitError(10_000)

    # Assert
    assert isinstance(error, ValueError)
    assert str(error) == "samples × number of sequences must be at most 10000"
