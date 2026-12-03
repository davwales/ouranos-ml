from unittest.mock import patch

import pytest
from fastapi import FastAPI

from ouranos_ml.features.plutus.forecast.generator import ForecastGenerator, HorizonError, SampleLimitError
from ouranos_ml.features.plutus.forecast.quantile_mlp import QuantileMlpGenerator
from ouranos_ml.features.plutus.forecast.schemas import MAX_FORECAST_SEQUENCES
from ouranos_ml.features.plutus.router import plutus_router
from tests.ouranos_ml.shared.factories.forecast_factories import make_forecast_band, make_forecast_point, make_sequence


@pytest.fixture
def app() -> FastAPI:
    """FastAPI app mounting only the plutus router (mocked torch via root conftest)."""
    application = FastAPI()
    application.include_router(plutus_router)
    return application


def _generator_expecting_30_points() -> ForecastGenerator:
    """Build a ForecastGenerator that skips artifact loading and expects 30-point sequences."""
    generator = QuantileMlpGenerator.__new__(QuantileMlpGenerator)
    generator.sequence_length = 30
    generator.horizon = 7
    return generator


def _sequence_payload(length: int) -> list[dict]:
    """Serialize a sequence of the given length into request-body form."""
    return [point.model_dump(by_alias=True) for point in make_sequence(length)]


def _payload(num_predictions: int) -> dict:
    """Build a valid forecast request body."""
    return {
        "points": [[make_forecast_point().model_dump(by_alias=True) for _ in range(30)]],
        "numPredictions": num_predictions,
    }


@pytest.mark.asyncio
async def test_forecast_endpoint_when_post_valid_should_return_200(async_client):
    # Arrange
    with patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_points") as mock_forecast:
        mock_forecast.return_value = [[make_forecast_point(average_price=42.0)]]
        payload = _payload(1)

        # Act
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 200


@pytest.mark.asyncio
async def test_forecast_endpoint_when_post_should_pass_parsed_request_to_service(async_client):
    # Arrange
    with patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_points") as mock_forecast:
        mock_forecast.return_value = [[make_forecast_point(average_price=10.0)]]
        payload = _payload(1)

        # Act
        await async_client.post("/plutus/forecast", json=payload)

    # Assert
    args = mock_forecast.call_args.args
    assert len(args[0]) == 1
    assert len(args[0][0]) == 30
    assert args[0][0][0].average_price == make_forecast_point().average_price
    assert args[1] == 1
    assert args[2] is None


@pytest.mark.asyncio
async def test_forecast_endpoint_when_post_should_return_snake_case_wire_format(async_client):
    # Arrange
    with patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_points") as mock_forecast:
        mock_forecast.return_value = [[make_forecast_point(average_price=10.0)]]
        payload = _payload(1)

        # Act
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    body = response.json()
    assert "average_price" in body[0][0]
    assert "averagePrice" not in body[0][0]


@pytest.mark.asyncio
async def test_forecast_endpoint_when_num_predictions_zero_should_return_422(async_client):
    # Arrange
    payload = _payload(0)

    # Act
    response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_forecast_endpoint_when_num_predictions_negative_should_return_422(async_client):
    # Arrange
    payload = _payload(-1)

    # Act
    response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_forecast_endpoint_when_missing_points_should_return_422(async_client):
    # Arrange
    payload = {"numPredictions": 3}

    # Act
    response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_forecast_endpoint_when_missing_num_predictions_should_return_422(async_client):
    # Arrange
    sequence = [make_forecast_point().model_dump(by_alias=True) for _ in range(30)]
    payload = {"points": [sequence]}

    # Act
    response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_forecast_endpoint_when_sequence_wrong_length_should_return_422_per_bad_sequence(async_client):
    # Arrange
    payload = {
        "points": [_sequence_payload(30), _sequence_payload(20), _sequence_payload(31)],
        "numPredictions": 1,
    }

    # Act
    with patch(
        "ouranos_ml.features.plutus.forecast.service.get_forecast_generator",
        return_value=_generator_expecting_30_points(),
    ):
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422
    assert response.json() == {
        "detail": [
            {
                "type": "value_error",
                "loc": ["body", "points", 1],
                "msg": "Sequence must have exactly 30 points",
                "input": 20,
            },
            {
                "type": "value_error",
                "loc": ["body", "points", 2],
                "msg": "Sequence must have exactly 30 points",
                "input": 31,
            },
        ]
    }


@pytest.mark.asyncio
async def test_forecast_endpoint_when_too_many_sequences_should_return_422(async_client):
    # Arrange
    sequence = _sequence_payload(30)
    payload = {"points": [sequence] * (MAX_FORECAST_SEQUENCES + 1), "numPredictions": 1}

    # Act
    with patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_points") as mock_forecast:
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "too_long"
    assert response.json()["detail"][0]["loc"] == ["body", "points"]
    mock_forecast.assert_not_called()


@pytest.mark.asyncio
async def test_forecast_endpoint_when_points_empty_should_return_422(async_client):
    # Arrange
    payload = {"points": [], "numPredictions": 1}

    # Act
    response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "too_short"


@pytest.mark.asyncio
async def test_forecast_endpoint_when_samples_set_should_return_bands(async_client):
    # Arrange
    payload = {**_payload(1), "samples": 20}

    # Act
    with (
        patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_bands") as mock_bands,
        patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_points") as mock_points,
    ):
        mock_bands.return_value = [[make_forecast_band(median_price=10.0)]]
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 200
    band = response.json()[0][0]
    assert set(band) == {"lower", "median", "upper"}
    assert band["median"]["average_price"] == 10.0
    assert mock_bands.call_args.args[1:] == (1, 20, None)
    mock_points.assert_not_called()


@pytest.mark.asyncio
async def test_forecast_endpoint_when_samples_omitted_should_return_points(async_client):
    # Arrange
    payload = _payload(1)

    # Act
    with (
        patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_bands") as mock_bands,
        patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_points") as mock_points,
    ):
        mock_points.return_value = [[make_forecast_point(average_price=10.0)]]
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 200
    assert response.json() == [[make_forecast_point(average_price=10.0).model_dump(by_alias=True)]]
    mock_bands.assert_not_called()


@pytest.mark.asyncio
async def test_forecast_endpoint_when_num_predictions_exceeds_horizon_should_return_422(async_client):
    # Arrange
    payload = _payload(8)

    # Act
    with patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_points", side_effect=HorizonError(8, 7)):
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["loc"] == ["body", "num_predictions"]
    assert error["input"] == 8
    assert error["ctx"] == {"le": 7}


@pytest.mark.asyncio
async def test_forecast_endpoint_when_bands_exceed_horizon_should_return_422(async_client):
    # Arrange
    payload = {**_payload(8), "samples": 10}

    # Act
    with patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_bands", side_effect=HorizonError(8, 7)):
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422
    assert response.json()["detail"][0]["loc"] == ["body", "num_predictions"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["plutus-forecasting-v1", "plutus-forecasting-v2"])
async def test_forecast_endpoint_when_model_given_should_pass_it_to_service(async_client, model):
    # Arrange
    payload = {**_payload(14), "model": model}

    # Act
    with patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_points") as mock_forecast:
        mock_forecast.return_value = [[make_forecast_point()] * 14]
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 200
    assert mock_forecast.call_args.args[1:] == (14, model)


@pytest.mark.asyncio
async def test_forecast_endpoint_when_model_unknown_should_return_422(async_client):
    # Arrange
    payload = {**_payload(1), "model": "../../etc"}

    # Act
    with patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_points") as mock_forecast:
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422
    (error,) = response.json()["detail"]
    assert error["type"] == "literal_error"
    assert error["loc"] == ["body", "model"]
    mock_forecast.assert_not_called()


@pytest.mark.asyncio
async def test_forecast_endpoint_when_sample_limit_exceeded_should_return_422(async_client):
    # Arrange
    payload = {**_payload(1), "samples": 100, "model": "plutus-forecasting-v1"}

    # Act
    with patch("ouranos_ml.features.plutus.forecast.endpoint.forecast_bands", side_effect=SampleLimitError(10_000)):
        response = await async_client.post("/plutus/forecast", json=payload)

    # Assert
    assert response.status_code == 422
    assert response.json()["detail"] == [
        {
            "type": "value_error",
            "loc": ["body", "samples"],
            "msg": "samples × number of sequences must be at most 10000",
            "input": 100,
        }
    ]
