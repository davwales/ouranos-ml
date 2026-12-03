import pytest

from ouranos_ml.features.plutus.forecast.schemas import MAX_FORECAST_SEQUENCES, ForecastRequest
from pydantic import ValidationError
from tests.ouranos_ml.shared.factories.forecast_factories import (
    make_forecast_band,
    make_forecast_point,
    make_forecast_request,
    make_sequence,
)


def test_forecast_request_when_valid_should_accept():
    # Arrange
    points = [make_sequence(30)]

    # Act
    request = ForecastRequest(points=points, num_predictions=3)

    # Assert
    assert request.points == points
    assert request.num_predictions == 3


def test_forecast_request_when_points_missing_should_raise_validation_error():
    # Arrange

    # Act & Assert
    with pytest.raises(ValidationError):
        ForecastRequest(num_predictions=3)


def test_forecast_request_when_num_predictions_missing_should_raise_validation_error():
    # Arrange
    points = [make_sequence(30)]

    # Act & Assert
    with pytest.raises(ValidationError):
        ForecastRequest(points=points)


def test_forecast_request_when_serialized_should_use_field_names():
    # Arrange
    request = make_forecast_request(num_predictions=5)

    # Act
    data = request.model_dump(by_alias=True)

    # Assert
    assert "num_predictions" in data
    assert "numPredictions" not in data


def test_plutus_forecast_point_when_serialized_should_use_field_names():
    # Arrange
    point = make_forecast_point()

    # Act
    data = point.model_dump(by_alias=True)

    # Assert
    assert "average_price" in data
    assert "min_price" in data
    assert "max_price" in data


def test_forecast_request_when_points_empty_should_raise_validation_error():
    # Arrange
    points = []

    # Act & Assert
    with pytest.raises(ValidationError, match="too_short"):
        ForecastRequest(points=points, num_predictions=3)


def test_forecast_request_when_sequence_empty_should_raise_validation_error():
    # Arrange
    points = [make_sequence(30), []]

    # Act & Assert
    with pytest.raises(ValidationError, match="too_short"):
        ForecastRequest(points=points, num_predictions=3)


def test_forecast_request_when_points_at_max_should_accept():
    # Arrange
    points = [make_sequence(30)] * MAX_FORECAST_SEQUENCES

    # Act
    request = ForecastRequest(points=points, num_predictions=3)

    # Assert
    assert len(request.points) == MAX_FORECAST_SEQUENCES


def test_forecast_request_when_points_exceed_max_should_raise_validation_error():
    # Arrange
    points = [make_sequence(30)] * (MAX_FORECAST_SEQUENCES + 1)

    # Act & Assert
    with pytest.raises(ValidationError, match="too_long"):
        ForecastRequest(points=points, num_predictions=3)


def test_forecast_request_when_samples_omitted_should_default_to_none():
    # Act
    request = make_forecast_request()

    # Assert
    assert request.samples is None


@pytest.mark.parametrize("samples", [0, 1, 101])
def test_forecast_request_when_samples_out_of_range_should_raise_validation_error(samples):
    # Act & Assert
    with pytest.raises(ValidationError):
        make_forecast_request(samples=samples)


def test_forecast_request_when_many_sequences_sampled_should_accept():
    # Arrange
    points = [make_sequence(30)] * MAX_FORECAST_SEQUENCES

    # Act
    request = make_forecast_request(points=points, samples=100)

    # Assert
    assert request.samples == 100


def test_forecast_request_when_model_omitted_should_default_to_none():
    # Act
    request = make_forecast_request()

    # Assert
    assert request.model is None


@pytest.mark.parametrize("model", ["plutus-forecasting-v1", "plutus-forecasting-v2"])
def test_forecast_request_when_model_known_should_accept(model):
    # Act
    request = ForecastRequest.model_validate(
        {"points": [[make_forecast_point()] * 30], "numPredictions": 1, "model": model}
    )

    # Assert
    assert request.model == model


@pytest.mark.parametrize("model", ["plutus-forecasting-v3", "v1", "../plutus-forecasting-v1"])
def test_forecast_request_when_model_unknown_should_raise_validation_error(model):
    # Act & Assert
    with pytest.raises(ValidationError, match="literal_error|Input should be"):
        ForecastRequest.model_validate({"points": [[make_forecast_point()] * 30], "numPredictions": 1, "model": model})


def test_forecast_band_when_serialized_should_nest_snake_case_points():
    # Arrange
    band = make_forecast_band(median_price=10.0)

    # Act
    data = band.model_dump(by_alias=True)

    # Assert
    assert set(data) == {"lower", "median", "upper"}
    assert data["median"]["average_price"] == 10.0
