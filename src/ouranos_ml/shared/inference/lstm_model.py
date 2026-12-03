"""The v1 Plutus forecasting model: an LSTM over max-scaled windows, rolled forward one day at a time.

Kept for serving ``plutus-forecasting-v1``; nothing trains it any more.
"""

from torch import Tensor, nn


class LstmModel(nn.Module):
    """Maps ``(batch, sequence, input_size)`` windows to ``(batch, prediction_horizon, output_size)`` predictions."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        prediction_horizon: int,
        output_size: int,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.prediction_horizon = prediction_horizon
        self.output_size = output_size

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout,
        )

        self.linear = nn.Linear(hidden_size, prediction_horizon * output_size)

    def forward(self, x: Tensor) -> Tensor:
        """Forward pass through the model."""
        # Copies (the Monte Carlo dropout model is a deepcopy) leave the weights fragmented for cuDNN.
        self.lstm.flatten_parameters()
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        predictions = self.linear(last_hidden)
        return predictions.reshape(x.size(0), self.prediction_horizon, self.output_size)
