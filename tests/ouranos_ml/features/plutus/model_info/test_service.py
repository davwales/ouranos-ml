import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from ouranos_ml.features.plutus.model_info.service import _read_model_info, handle

GET_SETTINGS = "ouranos_ml.features.plutus.model_info.service.get_settings"
_PARAMS = {
    "architecture": "quantile_mlp",
    "sequence_length": 30,
    "prediction_horizon": 7,
    "feature_fields": ["average_price", "min_price", "max_price", "volume"],
}


@pytest.fixture(autouse=True)
def fresh_cache():
    _read_model_info.cache_clear()
    yield
    _read_model_info.cache_clear()


def _write_artifact(tmp_path: Path, params: dict, metrics: dict | None = None) -> MagicMock:
    """Write an artifact to ``tmp_path/plutus-test`` and return settings that make it the configured model."""
    model_dir = tmp_path / "plutus-test"
    model_dir.mkdir()
    (model_dir / "params.json").write_text(json.dumps(params))
    if metrics is not None:
        (model_dir / "metrics.json").write_text(json.dumps(metrics))
    return MagicMock(models_dir=str(tmp_path), plutus_forecast_model_name="plutus-test")


def test_handle_when_model_omitted_should_describe_configured_model_with_its_metrics(tmp_path):
    # Arrange
    metrics = {"trained_at": "2026-12-03T04:27:04+00:00", "horizons": [{"horizon": 1, "rank_ic": 0.1}]}
    settings = _write_artifact(tmp_path, _PARAMS, metrics)

    # Act
    with patch(GET_SETTINGS, return_value=settings):
        info = handle()

    # Assert
    assert info.model == "plutus-test"
    assert info.architecture == "quantile_mlp"
    assert info.sequence_length == 30
    assert info.feature_fields == ["average_price", "min_price", "max_price", "volume"]
    assert info.prediction_horizon == 7
    assert info.metrics == metrics


def test_handle_when_artifact_has_no_horizon_or_metrics_should_return_them_as_none(tmp_path):
    # Arrange
    params = {key: value for key, value in _PARAMS.items() if key != "prediction_horizon"}
    settings = _write_artifact(tmp_path, {**params, "architecture": "lstm"})

    # Act
    with patch(GET_SETTINGS, return_value=settings):
        info = handle("plutus-test")

    # Assert
    assert info.architecture == "lstm"
    assert info.prediction_horizon is None
    assert info.metrics is None


def test_handle_when_called_twice_should_read_the_artifact_once(tmp_path):
    # Arrange
    settings = _write_artifact(tmp_path, _PARAMS)

    # Act
    with patch(GET_SETTINGS, return_value=settings):
        first = handle()
        (tmp_path / "plutus-test" / "params.json").unlink()
        second = handle()

    # Assert
    assert first is second


def test_handle_when_artifact_missing_should_raise_file_not_found(tmp_path):
    # Arrange
    settings = MagicMock(models_dir=str(tmp_path), plutus_forecast_model_name="plutus-test")

    # Act & Assert
    with patch(GET_SETTINGS, return_value=settings), pytest.raises(FileNotFoundError):
        handle()


@pytest.mark.parametrize(
    ("model", "architecture", "horizon", "has_metrics"),
    [("plutus-forecasting-v1", "lstm", None, False), ("plutus-forecasting-v2", "quantile_mlp", 7, True)],
)
def test_handle_when_committed_artifact_should_describe_it(model, architecture, horizon, has_metrics):
    # Act
    info = handle(model)

    # Assert
    assert info.architecture == architecture
    assert info.sequence_length == 30
    assert info.prediction_horizon == horizon
    assert (info.metrics is not None) == has_metrics
