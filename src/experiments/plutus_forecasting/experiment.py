import argparse
import json
import logging
import os
import random
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numpy.lib.stride_tricks import sliding_window_view
from torch.utils.data import DataLoader, TensorDataset

from experiments.base_experiment import BaseExperiment
from ouranos_ml.shared.domain.core.settings import get_settings
from ouranos_ml.shared.inference.harness import TrainingHarness
from ouranos_ml.shared.inference.model import FIELDS, QUANTILES, SEQUENCE_LENGTH, Model, to_offsets, window_features

_DEFAULT_DATA_PATH = "datasets/plutus.trades.training.daily.csv"
_DEFAULT_SEED = 42
_DEFAULT_EPOCHS = 60
_HORIZON = 7
_HIDDEN_SIZE = 256
_DROPOUT = 0.1
_LEARNING_RATE = 1e-3
_BATCH_SIZE = 2048
# The loss is about the average price; min, max and volume are secondary heads.
_FIELD_WEIGHTS = (1.0, 0.2, 0.2, 0.2)
# Days with fewer complete windows than this are left out of the daily rank correlations.
_MIN_SYMBOLS_PER_DAY = 20
_CSV_COLUMNS = {
    "symbolId": "symbol",
    "bucket": "day",
    "averagePrice": "average_price",
    "minPrice": "min_price",
    "maxPrice": "max_price",
    "volume": "volume",
}


@dataclass
class _Windows:
    """Complete 30-day windows, the 7 days after each, and when each window ends."""

    windows: np.ndarray  # (n, 30, 4)
    future: np.ndarray  # (n, 7 + 1, 4); NaN where a day had no trades. The extra day scores a next-day entry.
    end_day: np.ndarray  # (n,) datetime64[D]
    traded_value: np.ndarray  # (n,) median daily traded value over the window

    def subset(self, mask: np.ndarray) -> "_Windows":
        return _Windows(self.windows[mask], self.future[mask], self.end_day[mask], self.traded_value[mask])


class PlutusForecastingExperiment(BaseExperiment):
    """Trains the Plutus forecaster: direct 1-7 day quantiles of each field, scored against naive baselines."""

    NAME: str = "plutus_forecasting"

    def __init__(
        self,
        data_path: str = _DEFAULT_DATA_PATH,
        output_dir: str | None = None,
        seed: int = _DEFAULT_SEED,
        symbol_limit: int | None = None,
        epochs: int = _DEFAULT_EPOCHS,
        members: int = 3,
        min_traded_value: float = 50e6,
        test_days: int = 42,
        val_days: int = 21,
    ) -> None:
        """Initializes the experiment.

        Args:
            data_path: The daily trades CSV to train on (one market; see the README for the export query).
            output_dir: Where the model artifact is written. None uses ``MODELS_DIR/PLUTUS_FORECAST_MODEL_NAME``,
                the directory the service loads from.
            seed: Seeds Python, NumPy and torch. Ensemble member ``i`` uses ``seed + i``.
            symbol_limit: Train on only the first N symbols, useful for quick development runs. None trains on every
                symbol.
            epochs: The maximum number of epochs per member; early stopping usually ends it sooner.
            members: How many independently trained MLPs the model averages.
            min_traded_value: Train and score only windows whose median daily traded value reaches this. Illiquid
                symbols are noisy, and the forecasts are used to choose what to trade.
            test_days: Window end days held out for the final scores, the most recent ones.
            val_days: Window end days before the test set used for early stopping.
        """
        self.data_path = data_path
        self.output_dir = output_dir
        self.seed = seed
        self.symbol_limit = symbol_limit
        self.epochs = epochs
        self.members = members
        self.min_traded_value = min_traded_value
        self.test_days = test_days
        self.val_days = val_days

    @classmethod
    def add_arguments(cls, parser: argparse.ArgumentParser) -> None:
        """Adds the experiment's CLI options."""
        parser.add_argument(
            "--data",
            dest="data_path",
            default=_DEFAULT_DATA_PATH,
            help="daily trades CSV to train on (default: %(default)s)",
        )
        parser.add_argument(
            "--output-dir", help="artifact directory (default: $MODELS_DIR/$PLUTUS_FORECAST_MODEL_NAME)"
        )
        parser.add_argument("--seed", type=int, default=_DEFAULT_SEED, help="random seed (default: %(default)s)")
        parser.add_argument("--symbol-limit", type=int, help="train on only the first N symbols")
        parser.add_argument(
            "--epochs", type=int, default=_DEFAULT_EPOCHS, help="max epochs per member (default: %(default)s)"
        )
        parser.add_argument("--members", type=int, default=3, help="ensemble size (default: %(default)s)")
        parser.add_argument(
            "--min-traded-value",
            type=float,
            default=50e6,
            help="minimum median daily traded value of a window (default: %(default)s)",
        )
        parser.add_argument(
            "--test-days", type=int, default=42, help="most recent window end days held out (default: %(default)s)"
        )
        parser.add_argument(
            "--val-days", type=int, default=21, help="window end days used for early stopping (default: %(default)s)"
        )

    def run(self) -> None:
        """Main entry point for the plutus forecasting experiment."""
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        logging.info("Starting the plutus forecasting experiment (seed=%s).", self.seed)

        settings = get_settings()
        base_path = Path(self.output_dir or Path(settings.models_dir) / settings.plutus_forecast_model_name)
        base_path.mkdir(parents=True, exist_ok=True)

        data = self._build_windows(self._load(), self.min_traded_value)
        train, val, test = self._split(data)
        logging.info("Windows: %s train, %s validation, %s test.", *(len(s.end_day) for s in (train, val, test)))
        if min(len(s.end_day) for s in (train, val, test)) == 0:
            raise ValueError("Not enough data for the train, validation and test splits.")

        model = self._train(train, val)

        logging.info("Scoring the hold-out...")
        metrics = self._score(model, test)
        for row in metrics["horizons"]:
            logging.info(
                "Day %s: median error %.2f%% (last value %.2f%%), bias %+.2f%%, direction %.1f%%, "
                "tradeable rank IC %.3f",
                row["horizon"],
                row["model"]["median_error_pct"],
                row["last_value"]["median_error_pct"],
                row["model"]["median_bias_pct"],
                row["model"]["direction_accuracy_pct"],
                row["model"]["path_rank_ic"],
            )

        model_path = base_path / "model.pth"
        tmp_model_path = model_path.with_suffix(".pth.tmp")
        torch.save(model.cpu().state_dict(), tmp_model_path)
        os.replace(tmp_model_path, model_path)
        params: dict[str, Any] = {
            "architecture": "quantile_mlp",
            "sequence_length": SEQUENCE_LENGTH,
            "prediction_horizon": _HORIZON,
            "feature_fields": list(FIELDS),
            "quantiles": list(QUANTILES),
            "hidden_size": _HIDDEN_SIZE,
            "members": self.members,
            "dropout": _DROPOUT,
        }
        (base_path / "params.json").write_text(json.dumps(params, indent=4) + "\n")
        metrics_record = {
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "data_path": str(self.data_path),
            "seed": self.seed,
            "min_traded_value": self.min_traded_value,
            "splits": {
                name: {
                    "first_day": str(split.end_day.min()),
                    "last_day": str(split.end_day.max()),
                    "windows": len(split.end_day),
                }
                for name, split in (("train", train), ("validation", val), ("test", test))
            },
            **metrics,
        }
        (base_path / "metrics.json").write_text(json.dumps(metrics_record, indent=4) + "\n")
        logging.info("Saved the model, params and metrics to %s.", base_path)

    def _load(self) -> pl.DataFrame:
        logging.info("Loading data from %s...", self.data_path)
        df = (
            pl.read_csv(self.data_path, columns=list(_CSV_COLUMNS), infer_schema_length=None)
            .rename(_CSV_COLUMNS)
            .with_columns(pl.col("day").str.slice(0, 10).str.to_date(), pl.col(list(FIELDS)).cast(pl.Float64))
            .filter(pl.col("volume") > 0, pl.col("average_price") > 0)
        )
        if self.symbol_limit is not None:
            symbols = df["symbol"].unique(maintain_order=True)
            df = df.filter(pl.col("symbol").is_in(symbols.head(self.symbol_limit).to_list()))
            logging.info("Limited data to the first %s of %s symbols.", self.symbol_limit, len(symbols))
        return df

    @staticmethod
    def _build_windows(df: pl.DataFrame, min_traded_value: float) -> _Windows:
        """Every complete 30-day window that is liquid enough, and the days after it.

        A window is complete when every day has trades, as pantheon only sends those. Liquidity is the window's median
        daily traded value, which the service could compute from a request too.
        """
        row_days = df["day"].to_numpy().astype("datetime64[D]")
        days = np.arange(row_days.min(), row_days.max() + 1, dtype="datetime64[D]")
        day_index = (row_days - days[0]).astype(np.int64)
        symbols = df["symbol"].unique().sort()
        symbol_index = df.select(pl.col("symbol").cast(pl.Enum(symbols))).to_series().to_physical().to_numpy()
        # float32 halves memory; seven significant digits are plenty for log-ratios.
        dense = np.full((len(symbols), len(days), len(FIELDS)), np.nan, dtype=np.float32)
        dense[symbol_index, day_index] = df.select(FIELDS).to_numpy()

        traded_value = sliding_window_view(dense[..., 0] * dense[..., 3], SEQUENCE_LENGTH, axis=1)
        complete = ~np.isnan(traded_value).any(axis=-1)
        symbol_rows, starts = np.nonzero(complete)
        median_value = np.median(traded_value[symbol_rows, starts], axis=1)
        liquid = median_value >= min_traded_value
        symbol_rows, starts, median_value = symbol_rows[liquid], starts[liquid], median_value[liquid]

        padding = np.full((len(symbols), _HORIZON + 1, len(FIELDS)), np.nan, dtype=np.float32)
        spans = np.concatenate((dense, padding), axis=1)[
            symbol_rows[:, None], starts[:, None] + np.arange(SEQUENCE_LENGTH + _HORIZON + 1)[None, :]
        ]
        return _Windows(
            windows=spans[:, :SEQUENCE_LENGTH],
            future=spans[:, SEQUENCE_LENGTH:],
            end_day=days[starts + SEQUENCE_LENGTH - 1],
            traded_value=median_value,
        )

    def _split(self, data: _Windows) -> tuple[_Windows, _Windows, _Windows]:
        """Time-ordered splits with a gap of the horizon between them, so no target leaks into the next split."""
        gap = np.timedelta64(_HORIZON + 1, "D")
        # The last windows whose whole horizon (plus the next-day entry) is observed.
        test_end = data.end_day.max() - gap
        test_start = test_end - np.timedelta64(self.test_days - 1, "D")
        val_end = test_start - gap
        val_start = val_end - np.timedelta64(self.val_days - 1, "D")
        train_end = val_start - gap
        day = data.end_day
        return (
            data.subset(day <= train_end),
            data.subset((day >= val_start) & (day <= val_end)),
            data.subset((day >= test_start) & (day <= test_end)),
        )

    def _loader(self, data: _Windows, shuffle: bool) -> DataLoader:
        windows = torch.from_numpy(data.windows)
        targets = to_offsets(windows, torch.from_numpy(data.future[:, :_HORIZON])).float()
        return DataLoader(TensorDataset(windows.float(), targets), batch_size=_BATCH_SIZE, shuffle=shuffle)

    def _train(self, train: _Windows, val: _Windows) -> Model:
        """Trains each ensemble member separately, with its own seed, then averages them in one model."""
        train_loader, val_loader = self._loader(train, shuffle=True), self._loader(val, shuffle=False)
        model = Model(horizon=_HORIZON, hidden_size=_HIDDEN_SIZE, members=self.members, dropout=_DROPOUT)
        model.set_normalization(window_features(torch.from_numpy(train.windows)))
        for i in range(self.members):
            logging.info("Training member %s of %s...", i + 1, self.members)
            torch.manual_seed(self.seed + i)
            member = Model(horizon=_HORIZON, hidden_size=_HIDDEN_SIZE, members=1, dropout=_DROPOUT)
            member.feature_mean.copy_(model.feature_mean)
            member.feature_std.copy_(model.feature_std)
            optimizer = torch.optim.AdamW(member.parameters(), lr=_LEARNING_RATE, weight_decay=1e-4)
            harness = TrainingHarness(member, optimizer, _pinball_loss)
            harness.train(train_loader, val_loader, epochs=self.epochs, early_stopping=5)
            logging.info("Member %s validation loss: %.6f", i + 1, harness.validate(val_loader))
            model.members[i].load_state_dict(member.members[0].cpu().state_dict())
        return model.eval()

    def _score(self, model: Model, test: _Windows) -> dict[str, Any]:
        """Per-horizon average-price scores on the hold-out for the model and two naive baselines."""
        device = next(model.parameters()).device
        windows = torch.from_numpy(test.windows)
        with torch.inference_mode():
            offsets = torch.cat([model(chunk.to(device)).cpu() for chunk in windows.split(8192)]).double()
        log_last = np.log(test.windows[:, -1, 0])
        actual = np.log(test.future[..., 0]) - log_last[:, None]  # (n, horizon + 1)
        predictions = {
            "model": offsets[:, :, 0, 1].numpy(),
            "last_value": np.zeros((len(log_last), _HORIZON)),
            "median_3_day": np.repeat(
                (np.median(np.log(test.windows[:, -3:, 0]), axis=1) - log_last)[:, None], _HORIZON, 1
            ),
        }
        observed = ~np.isnan(actual[:, :_HORIZON])
        coverage = [
            {
                f"below_p{int(q * 100)}_pct": float(
                    np.mean(actual[observed[:, h], h] < offsets[observed[:, h], h, 0, k].numpy()) * 100
                )
                for k, q in enumerate(QUANTILES)
            }
            for h in range(_HORIZON)
        ]
        horizons = []
        for h in range(_HORIZON):
            row: dict[str, Any] = {"horizon": h + 1, "windows": int(observed[:, h].sum()), "coverage": coverage[h]}
            for name, prediction in predictions.items():
                row[name] = _scores(prediction, actual, test.end_day, h)
            horizons.append(row)
        return {"horizons": horizons}


def _scores(prediction: np.ndarray, actual: np.ndarray, end_day: np.ndarray, h: int) -> dict[str, float]:
    """How a ``(n, horizon)`` log-return prediction did on day ``h + 1``.

    The rank correlations are Spearman's, per window end day, averaged over days: ``rank_ic`` against the move from the
    last price, as pantheon's margin measures it, and ``path_rank_ic`` against the move from the next day's price to day
    ``h + 1`` (zero on day 1), which a buyer who sees the forecast could actually have caught.
    """
    observed = ~np.isnan(actual[:, h])
    predicted, realised = prediction[observed, h], actual[observed, h]
    error = np.exp(predicted - realised) - 1.0
    moved = realised != 0
    scores = {
        "median_error_pct": float(np.median(np.abs(error)) * 100),
        "median_bias_pct": float(np.median(error) * 100),
        "direction_accuracy_pct": float(np.mean((predicted[moved] > 0) == (realised[moved] > 0)) * 100),
        "rank_ic": _daily_rank_ic(predicted, realised, end_day[observed]),
    }
    path_observed = observed & ~np.isnan(actual[:, 0])
    scores["path_rank_ic"] = (
        _daily_rank_ic(
            prediction[path_observed, h] - prediction[path_observed, 0],
            actual[path_observed, h] - actual[path_observed, 0],
            end_day[path_observed],
        )
        if h > 0
        else 0.0
    )
    return scores


def _daily_rank_ic(predicted: np.ndarray, realised: np.ndarray, end_day: np.ndarray) -> float:
    df = pl.DataFrame({"day": end_day, "predicted": predicted, "realised": realised})
    daily = (
        df.group_by("day")
        .agg(ic=pl.corr("predicted", "realised", method="spearman"), n=pl.len())
        .filter(pl.col("n") >= _MIN_SYMBOLS_PER_DAY)
        .drop_nans("ic")
    )
    return float(daily["ic"].to_numpy().mean()) if len(daily) else 0.0


def _pinball_loss(prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Quantile loss over ``(batch, horizon, field, quantile)`` predictions; NaN targets (no trades) are skipped."""
    quantiles = prediction.new_tensor(QUANTILES)
    weights = prediction.new_tensor(_FIELD_WEIGHTS)
    observed = ~torch.isnan(target)
    error = torch.nan_to_num(target)[..., None] - prediction
    loss = torch.maximum(quantiles * error, (quantiles - 1) * error).mean(dim=-1)
    weighted = loss * weights * observed
    return weighted.sum() / (weights * observed).sum().clamp_min(1.0)
