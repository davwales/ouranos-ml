import json
from unittest.mock import MagicMock, patch

import pytest

from ouranos_ml.features.plutus.forecast.generator import ForecastGenerator, SequenceLengthError
from ouranos_ml.features.plutus.forecast.service import (
    forecast_bands,
    forecast_points,
    get_forecast_generator,
    load_forecast_generator,
)
from tests.conftest import TORCH_AVAILABLE
from tests.ouranos_ml.shared.factories.forecast_factories import (
    make_forecast_band,
    make_forecast_point,
    make_sequence,
)
from tests.ouranos_ml.shared.otel_mocks import patch_operation_telemetry

SERVICE = "ouranos_ml.features.plutus.forecast.service"
_PARAMS = {
    "architecture": "quantile_mlp",
    "sequence_length": 30,
    "prediction_horizon": 7,
    "feature_fields": ["average_price", "min_price", "max_price", "volume"],
    "hidden_size": 8,
    "members": 2,
    "dropout": 0.0,
}

requires_torch = pytest.mark.skipif(not TORCH_AVAILABLE, reason="real torch is not installed")


@pytest.fixture(autouse=True)
def _clear_generator_cache():
    """Each test starts and ends with no cached generators."""
    get_forecast_generator.cache_clear()
    yield
    get_forecast_generator.cache_clear()


def _write_params(tmp_path, params: dict) -> MagicMock:
    """Write ``params.json`` to ``tmp_path/plutus-test`` and return settings pointing at ``tmp_path``."""
    model_dir = tmp_path / "plutus-test"
    model_dir.mkdir()
    (model_dir / "params.json").write_text(json.dumps(params))
    return MagicMock(models_dir=str(tmp_path))


@pytest.mark.parametrize(
    ("architecture", "generator_class"), [("quantile_mlp", "QuantileMlpGenerator"), ("lstm", "LstmGenerator")]
)
def test_load_forecast_generator_when_architecture_known_should_build_its_generator(
    tmp_path, architecture, generator_class
):
    # Arrange
    params = {**_PARAMS, "architecture": architecture}
    settings = _write_params(tmp_path, params)

    # Act
    with (
        patch(f"{SERVICE}.get_settings", return_value=settings),
        patch(f"{SERVICE}.{generator_class}") as generator,
        patch.dict(f"{SERVICE}._GENERATORS", {architecture: generator}),
    ):
        result = load_forecast_generator("plutus-test")

    # Assert
    generator.assert_called_once_with(params, tmp_path / "plutus-test")
    assert result is generator.return_value


@pytest.mark.parametrize("architecture", [None, "transformer"])
def test_load_forecast_generator_when_architecture_unsupported_should_raise_value_error(tmp_path, architecture):
    # Arrange
    params = {key: value for key, value in _PARAMS.items() if key != "architecture"}
    if architecture is not None:
        params["architecture"] = architecture
    settings = _write_params(tmp_path, params)

    # Act & Assert
    with (
        patch(f"{SERVICE}.get_settings", return_value=settings),
        pytest.raises(ValueError, match="architecture must be one of"),
    ):
        load_forecast_generator("plutus-test")


@pytest.mark.parametrize(
    "feature_fields",
    [
        None,
        ["average_price", "min_price", "max_price"],
        ["volume", "max_price", "average_price", "min_price"],
        ["average_price", "min_price", "max_price", "close_price"],
    ],
)
def test_load_forecast_generator_when_feature_fields_invalid_should_raise_value_error(tmp_path, feature_fields):
    # Arrange
    settings = _write_params(tmp_path, {**_PARAMS, "feature_fields": feature_fields})
    generator = MagicMock()

    # Act & Assert
    with (
        patch(f"{SERVICE}.get_settings", return_value=settings),
        patch.dict(f"{SERVICE}._GENERATORS", {"quantile_mlp": generator}),
        pytest.raises(ValueError, match="feature_fields"),
    ):
        load_forecast_generator("plutus-test")
    generator.assert_not_called()


def test_load_forecast_generator_when_params_missing_should_raise_os_error(tmp_path):
    # Arrange
    settings = MagicMock(models_dir=str(tmp_path))

    # Act & Assert
    with patch(f"{SERVICE}.get_settings", return_value=settings), pytest.raises(OSError):
        load_forecast_generator("missing")


@requires_torch
@pytest.mark.parametrize(
    ("model_name", "horizon", "num_predictions"),
    [("plutus-forecasting-v1", None, 14), ("plutus-forecasting-v2", 7, 7)],
)
def test_load_forecast_generator_when_committed_artifact_should_load_and_forecast(model_name, horizon, num_predictions):
    # Act
    generator = load_forecast_generator(model_name)
    (bands,) = generator.forecast_bands([make_sequence(30)], num_predictions, 20)

    # Assert
    assert generator.horizon == horizon
    assert len(bands) == num_predictions
    assert all(band.lower.average_price <= band.median.average_price <= band.upper.average_price for band in bands)


def test_get_forecast_generator_when_called_twice_should_load_each_model_once():
    # Act
    with patch(f"{SERVICE}.load_forecast_generator", side_effect=lambda name: MagicMock(name=name)) as load:
        first = get_forecast_generator("plutus-forecasting-v2")
        second = get_forecast_generator("plutus-forecasting-v2")
        other = get_forecast_generator("plutus-forecasting-v1")

    # Assert
    assert first is second
    assert other is not first
    assert [call.args[0] for call in load.call_args_list] == ["plutus-forecasting-v2", "plutus-forecasting-v1"]


def test_get_forecast_generator_when_loading_should_record_load_span_once():
    # Act
    with patch_operation_telemetry() as telemetry, patch(f"{SERVICE}.load_forecast_generator"):
        get_forecast_generator("plutus-forecasting-v2")
        get_forecast_generator("plutus-forecasting-v2")

    # Assert
    (span,) = telemetry.spans.get_finished_spans()
    assert span.name == "plutus.load_model"
    assert span.attributes["plutus.model"] == "plutus-forecasting-v2"
    duration = telemetry.durations["plutus.load_model"].record
    duration.assert_called_once()
    assert duration.call_args.args[1] == {"plutus.model": "plutus-forecasting-v2", "outcome": "completed"}


def test_forecast_points_when_model_omitted_should_use_the_configured_model():
    # Arrange
    mock_generator = MagicMock(spec=ForecastGenerator)
    forecast = [[make_forecast_point(average_price=42.0)] * 3]
    mock_generator.forecast.return_value = forecast
    sequences = [make_sequence(30)]

    # Act
    with patch(f"{SERVICE}.get_forecast_generator", return_value=mock_generator) as get_generator:
        result = forecast_points(sequences, 3)

    # Assert
    assert result is forecast
    get_generator.assert_called_once_with("plutus-forecasting-v2")
    mock_generator.forecast.assert_called_once_with(sequences, 3)


def test_forecast_points_when_model_given_should_use_that_model():
    # Arrange
    mock_generator = MagicMock(spec=ForecastGenerator)

    # Act
    with patch(f"{SERVICE}.get_forecast_generator", return_value=mock_generator) as get_generator:
        forecast_points([make_sequence(30)], 3, "plutus-forecasting-v1")

    # Assert
    get_generator.assert_called_once_with("plutus-forecasting-v1")


def test_forecast_points_when_sequence_not_30_points_should_raise_sequence_length_error():
    # Arrange
    mock_generator = MagicMock(spec=ForecastGenerator)
    mock_generator.forecast.side_effect = SequenceLengthError([0], 30)

    # Act & Assert
    with (
        patch(f"{SERVICE}.get_forecast_generator", return_value=mock_generator),
        pytest.raises(SequenceLengthError, match="30 points"),
    ):
        forecast_points([make_sequence(20)], 3)


def test_forecast_points_when_called_should_record_forecast_span():
    # Arrange
    mock_generator = MagicMock(spec=ForecastGenerator)
    mock_generator.forecast.return_value = [[make_forecast_point()] * 3] * 2

    # Act
    with (
        patch_operation_telemetry() as telemetry,
        patch(f"{SERVICE}.get_forecast_generator", return_value=mock_generator),
    ):
        forecast_points([make_sequence(30), make_sequence(30)], 3)

    # Assert
    (span,) = telemetry.spans.get_finished_spans()
    assert span.name == "plutus.forecast"
    assert dict(span.attributes) == {
        "plutus.sequence_count": 2,
        "plutus.num_predictions": 3,
        "plutus.bands": False,
        "plutus.model": "plutus-forecasting-v2",
        "outcome": "completed",
    }
    duration = telemetry.durations["plutus.forecast"].record
    duration.assert_called_once()
    assert duration.call_args.args[1] == {"plutus.model": "plutus-forecasting-v2", "outcome": "completed"}


def test_forecast_bands_when_called_should_return_generator_bands_and_record_samples():
    # Arrange
    mock_generator = MagicMock(spec=ForecastGenerator)
    bands = [[make_forecast_band()] * 3]
    mock_generator.forecast_bands.return_value = bands
    sequences = [make_sequence(30)]

    # Act
    with (
        patch_operation_telemetry() as telemetry,
        patch(f"{SERVICE}.get_forecast_generator", return_value=mock_generator) as get_generator,
    ):
        result = forecast_bands(sequences, 3, 20, "plutus-forecasting-v1")

    # Assert
    assert result is bands
    get_generator.assert_called_once_with("plutus-forecasting-v1")
    mock_generator.forecast_bands.assert_called_once_with(sequences, 3, 20)
    (span,) = telemetry.spans.get_finished_spans()
    assert span.attributes["plutus.bands"] is True
    assert span.attributes["plutus.samples"] == 20
    assert span.attributes["plutus.model"] == "plutus-forecasting-v1"
