from unittest.mock import patch

import pytest
from fastapi import FastAPI

from ouranos_ml.features.plutus.router import plutus_router
from tests.ouranos_ml.shared.factories.forecast_factories import make_model_info

HANDLE = "ouranos_ml.features.plutus.model_info.endpoint.handle"


@pytest.fixture
def app() -> FastAPI:
    """FastAPI app mounting only the plutus router (mocked torch via root conftest)."""
    application = FastAPI()
    application.include_router(plutus_router)
    return application


@pytest.mark.asyncio
async def test_model_info_when_model_omitted_should_describe_configured_model(async_client):
    # Arrange
    info = make_model_info(metrics={"trained_at": "2026-12-03T04:27:04+00:00"})

    # Act
    with patch(HANDLE, return_value=info) as handle:
        response = await async_client.get("/plutus/model")

    # Assert
    assert response.status_code == 200
    handle.assert_called_once_with(None)
    assert response.json() == {
        "model": "plutus-forecasting-v2",
        "architecture": "quantile_mlp",
        "sequence_length": 30,
        "feature_fields": ["average_price", "min_price", "max_price", "volume"],
        "prediction_horizon": 7,
        "metrics": {"trained_at": "2026-12-03T04:27:04+00:00"},
    }


@pytest.mark.asyncio
async def test_model_info_when_model_given_should_describe_that_model(async_client):
    # Arrange
    info = make_model_info(model="plutus-forecasting-v1", prediction_horizon=None)

    # Act
    with patch(HANDLE, return_value=info) as handle:
        response = await async_client.get("/plutus/model", params={"model": "plutus-forecasting-v1"})

    # Assert
    assert response.status_code == 200
    handle.assert_called_once_with("plutus-forecasting-v1")
    assert response.json()["prediction_horizon"] is None
    assert response.json()["metrics"] is None


@pytest.mark.asyncio
async def test_model_info_when_model_unknown_should_return_422(async_client):
    # Act
    response = await async_client.get("/plutus/model", params={"model": "plutus-forecasting-v9"})

    # Assert
    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "literal_error"
    assert response.json()["detail"][0]["loc"] == ["query", "model"]


@pytest.mark.asyncio
async def test_model_info_when_artifact_missing_should_return_404(async_client):
    # Act
    with patch(HANDLE, side_effect=FileNotFoundError("params.json")):
        response = await async_client.get("/plutus/model")

    # Assert
    assert response.status_code == 404
    assert response.json() == {"detail": "Plutus model artifacts not found"}
