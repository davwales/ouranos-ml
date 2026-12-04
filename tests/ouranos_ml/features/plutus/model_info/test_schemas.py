from tests.ouranos_ml.shared.factories.forecast_factories import make_model_info


def test_model_info_response_when_serialized_should_use_snake_case_and_keep_metrics_as_written():
    # Arrange
    info = make_model_info(metrics={"trained_at": "2026-12-03T04:27:04+00:00", "horizons": [{"horizon": 1}]})

    # Act
    data = info.model_dump(by_alias=True)

    # Assert
    assert data == {
        "model": "plutus-forecasting-v2",
        "architecture": "quantile_mlp",
        "sequence_length": 30,
        "feature_fields": ["average_price", "min_price", "max_price", "volume"],
        "prediction_horizon": 7,
        "metrics": {"trained_at": "2026-12-03T04:27:04+00:00", "horizons": [{"horizon": 1}]},
    }
