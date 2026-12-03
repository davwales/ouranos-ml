"""CPU smoke test for the plutus_forecasting experiment."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from tests.conftest import TORCH_AVAILABLE

pytestmark = pytest.mark.skipif(not TORCH_AVAILABLE, reason="real torch is not installed")

pl = pytest.importorskip("polars", reason="the experiments dependency group is not installed")

if TORCH_AVAILABLE:
    from experiments.main import main
    from ouranos_ml.features.plutus.forecast.service import load_forecast_generator
    from ouranos_ml.shared.domain.core.settings import get_settings
    from ouranos_ml.shared.domain.plutus.forecast_point import PlutusForecastPoint


def _write_trades_csv(path: Path, symbols: int = 30, days: int = 160) -> None:
    """Write a synthetic daily trades CSV with a missing day, enough days for every split and symbols to rank."""
    rng = np.random.default_rng(0)
    start = datetime(2025, 1, 1, tzinfo=UTC)
    rows = []
    for symbol in range(symbols):
        prices = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, days)))
        for day, price in enumerate(prices.tolist()):
            if symbol == 0 and day == 50:
                continue
            rows.append(
                {
                    "symbolId": f"symbol-{symbol}",
                    "bucket": (start + timedelta(days=day)).isoformat(),
                    "averagePrice": price,
                    "minPrice": price - 1,
                    "maxPrice": price + 1,
                    "volume": int(rng.integers(1, 1000)),
                }
            )
    pl.DataFrame(rows).write_csv(path)


@pytest.fixture
def clear_settings_cache() -> Iterator[None]:
    """Rebuild Settings from the patched environment, and drop them again afterwards."""
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.usefixtures("clear_settings_cache")
def test_plutus_forecasting_when_run_on_synthetic_data_should_write_a_loadable_model_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Arrange
    data_path = tmp_path / "trades.csv"
    _write_trades_csv(data_path)
    output_dir = tmp_path / "models" / "smoke"
    monkeypatch.setattr("experiments.main.configure_logging", lambda settings: None)
    monkeypatch.setenv("MODELS_DIR", str(tmp_path / "models"))

    # Act
    main(
        [
            "plutus_forecasting",
            "--data",
            str(data_path),
            "--output-dir",
            str(output_dir),
            "--epochs",
            "2",
            "--members",
            "2",
            "--min-traded-value",
            "0",
            "--test-days",
            "20",
            "--val-days",
            "10",
        ]
    )
    generator = load_forecast_generator("smoke")
    point = PlutusForecastPoint(average_price=100, min_price=99, max_price=101, volume=500)
    predictions = generator.forecast([[point] * generator.sequence_length], 7)
    metrics = json.loads((output_dir / "metrics.json").read_text())

    # Assert
    assert {p.name for p in output_dir.iterdir()} == {"model.pth", "params.json", "metrics.json"}
    assert len(predictions[0]) == 7
    assert [row["horizon"] for row in metrics["horizons"]] == list(range(1, 8))
    assert set(metrics["horizons"][0]) == {"horizon", "windows", "coverage", "model", "last_value", "median_3_day"}
    assert metrics["horizons"][6]["last_value"]["direction_accuracy_pct"] >= 0
    assert metrics["splits"]["train"]["last_day"] < metrics["splits"]["validation"]["first_day"]
    assert metrics["splits"]["validation"]["last_day"] < metrics["splits"]["test"]["first_day"]
