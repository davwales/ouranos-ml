"""The Plutus forecasting model: direct multi-horizon quantiles of each field's move from a 30-day window.

Training (``experiments.plutus_forecasting``) and serving (``features.plutus.forecast``) share everything here, so the
features and the target encoding cannot drift apart.
"""

import torch
from torch import Tensor, nn

FIELDS = ("average_price", "min_price", "max_price", "volume")
"""The window's fields, in the order of its last axis and of the model's field axis."""

QUANTILES = (0.1, 0.5, 0.9)
"""The quantiles of the model's last axis."""

SEQUENCE_LENGTH = 30
"""Window length the features are defined for."""

_RETURN_LAGS = (1, 2, 3, 5, 7, 14, 29)
_MEAN_WINDOWS = (3, 7, 14, 30)
FEATURE_COUNT = len(_RETURN_LAGS) + len(_MEAN_WINDOWS) + 15

# Per-field output scale: price offsets are log-returns of about a percent, volume offsets are log-ratios near one.
_MEDIAN_SCALE = (0.01, 0.01, 0.01, 1.0)
_SPREAD_SCALE = (0.02, 0.02, 0.02, 0.5)
_EPSILON = 1e-8


def window_features(windows: Tensor) -> Tensor:
    """Computes scale-free features from ``(batch, 30, 4)`` windows of average, min and max price and volume.

    Everything is a log-ratio within the window, except the log price level and the log median traded value, so a
    symbol's features do not depend on its price. Computed in float64; returned as float32.
    """
    windows = windows.double()
    average, low, high, volume = windows.clamp_min(_EPSILON).unbind(-1)
    log_price = average.log()
    log_volume = volume.log1p()
    last = log_price[:, -1]
    price_range = high.log() - low.log()
    spread = (windows[..., 2] - windows[..., 1]).clamp_min(_EPSILON)
    # Where the day's average sat between its extremes: near 1 when most volume traded at the instant-buy price.
    position = ((windows[..., 0] - windows[..., 1]) / spread).clamp(0.0, 1.0)
    daily_returns = log_price.diff(dim=1)
    features = [
        *(last - log_price[:, -1 - lag] for lag in _RETURN_LAGS),
        *(last - log_price[:, -size:].mean(dim=1) for size in _MEAN_WINDOWS),
        last - log_price[:, -7:].median(dim=1).values,
        last - log_price.amax(dim=1),
        last - log_price.amin(dim=1),
        price_range[:, -1],
        price_range[:, -7:].mean(dim=1),
        price_range.mean(dim=1),
        position[:, -1],
        position[:, -3:].mean(dim=1),
        position.mean(dim=1),
        daily_returns.std(dim=1),
        daily_returns[:, -7:].std(dim=1),
        log_volume[:, -1] - log_volume.mean(dim=1),
        log_volume[:, -3:].mean(dim=1) - log_volume.mean(dim=1),
        (average * volume).median(dim=1).values.log(),
        last,
    ]
    return torch.stack(features, dim=1).float()


def to_offsets(windows: Tensor, values: Tensor) -> Tensor:
    """Encodes future ``(batch, horizon, 4)`` values as the model's targets, relative to each window.

    Prices become log-ratios to the window's last average price; volume a log-ratio to the window's mean log volume.
    Missing values (NaN) stay NaN.
    """
    windows, values = windows.double(), values.double()
    last_price = windows[:, -1, 0].clamp_min(_EPSILON).log()[:, None, None]
    mean_volume = windows[..., 3].clamp_min(0.0).log1p().mean(dim=1)[:, None]
    prices = values[..., :3].clamp_min(_EPSILON).log() - last_price
    volume = values[..., 3].clamp_min(0.0).log1p() - mean_volume
    return torch.cat((prices, volume[..., None]), dim=-1)


def to_levels(windows: Tensor, offsets: Tensor) -> Tensor:
    """Decodes ``(batch, horizon, 4, quantile)`` offsets from the model back into prices and volumes."""
    windows, offsets = windows.double(), offsets.double()
    last_price = windows[:, -1, 0].clamp_min(_EPSILON)[:, None, None, None]
    mean_volume = windows[..., 3].clamp_min(0.0).log1p().mean(dim=1)[:, None, None]
    prices = last_price * offsets[:, :, :3].exp()
    volume = (mean_volume + offsets[:, :, 3]).expm1().clamp_min(0.0)
    return torch.cat((prices, volume[:, :, None]), dim=2)


class _Member(nn.Module):
    """One MLP of the ensemble, from normalized features to monotone quantile offsets."""

    median_scale: Tensor
    spread_scale: Tensor

    def __init__(self, horizon: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.horizon = horizon
        self.layers = nn.Sequential(
            nn.Linear(FEATURE_COUNT, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, horizon * len(FIELDS) * len(QUANTILES)),
        )
        self.register_buffer("median_scale", torch.tensor(_MEDIAN_SCALE))
        self.register_buffer("spread_scale", torch.tensor(_SPREAD_SCALE))

    def forward(self, features: Tensor) -> Tensor:
        """Returns ``(batch, horizon, field, quantile)`` offsets, ordered across quantiles by construction."""
        raw = self.layers(features).view(-1, self.horizon, len(FIELDS), len(QUANTILES))
        median = raw[..., 1] * self.median_scale
        lower = median - nn.functional.softplus(raw[..., 0]) * self.spread_scale
        upper = median + nn.functional.softplus(raw[..., 2]) * self.spread_scale
        return torch.stack((lower, median, upper), dim=-1)


class Model(nn.Module):
    """Neural network model used to forecast plutus datapoints.

    Maps raw ``(batch, 30, 4)`` windows to ``(batch, horizon, 4, 3)`` offsets: the p10/p50/p90 of each field on each of
    the next ``horizon`` days, encoded as in :func:`to_offsets`. Each horizon is predicted directly, not rolled. The
    output averages ``members`` independently trained MLPs. Feature normalization is part of the state dict.
    """

    feature_mean: Tensor
    feature_std: Tensor

    def __init__(self, horizon: int = 7, hidden_size: int = 256, members: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.horizon = horizon
        self.members = nn.ModuleList(_Member(horizon, hidden_size, dropout) for _ in range(members))
        self.register_buffer("feature_mean", torch.zeros(FEATURE_COUNT))
        self.register_buffer("feature_std", torch.ones(FEATURE_COUNT))

    def set_normalization(self, features: Tensor) -> None:
        """Standardizes features with the mean and standard deviation of ``features`` (the training set)."""
        self.feature_mean.copy_(features.mean(dim=0))
        self.feature_std.copy_(features.std(dim=0).clamp_min(1e-6))

    def forward(self, windows: Tensor) -> Tensor:
        """Forward pass through the model."""
        features = window_features(windows).to(self.feature_mean.device)
        features = ((features - self.feature_mean) / self.feature_std).clamp(-5.0, 5.0)
        return torch.stack([member(features) for member in self.members]).mean(dim=0)
