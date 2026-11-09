"""Long short-term memory network for Bitcoin Up outcomes.

The model maps the preprocessed input sequence to one probability per bin.
``pipeline.py`` retains bins 24 through 30 while supplying the full history.
"""

from torch import nn

from data.preprocess import FEATURE_NAMES


class LSTMModel(nn.Module):
    """Forecast Up probabilities with a forward-only LSTM.

    Parameters
    ----------
    hidden_size : int, default=4
        Number of features H in each recurrent hidden state and cell state.
    num_layers : int, default=1
        Number of stacked recurrent layers.
    inter_layer_dropout : float, default=0.0
        Probability of zeroing features passed between stacked recurrent
        layers during training. Used only when ``num_layers > 1``; ignored
        for a single recurrent layer.
    output_dropout : float, default=0.0
        Probability of zeroing a hidden feature before the linear output
        layer during training. This applies to the final recurrent layer's
        outputs, including when ``num_layers=1``.

    Notes
    -----
    All five features in ``FEATURE_NAMES`` enter the recurrent network.
    Hidden and cell states start at zero for every cycle on each call; no state is
    carried between calls. Each hidden state uses only bins observed so far.
    One linear output layer is shared across all bins. Inter-layer dropout
    acts between recurrent layers; output dropout acts before the linear
    layer. Both are disabled by ``eval()``.

    ``forward`` returns probabilities for the forecast pipeline. Use
    ``logits`` with ``nn.BCEWithLogitsLoss`` for training, selecting bins
    24 through 30 for training and validation losses.
    """

    def __init__(
        self,
        hidden_size=4,
        num_layers=1,
        inter_layer_dropout=0.0,
        output_dropout=0.0,
    ):
        """Initialize the recurrent stack and head with separate dropout rates."""
        super().__init__()
        self.recurrent = nn.LSTM(
            input_size=len(FEATURE_NAMES),
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=inter_layer_dropout if num_layers > 1 else 0.0,
        )
        self.output_dropout = nn.Dropout(output_dropout)
        self.output = nn.Linear(hidden_size, 1)

    def logits(self, X):
        """Compute an Up logit at every observed bin.

        Parameters
        ----------
        X : torch.Tensor
            Float32 inputs of shape ``(B, T, 5)`` in ``FEATURE_NAMES`` order,
            on the same device as the model. B counts cycles; T counts
            consecutive completed bins from opening, normally 30.

        Returns
        -------
        torch.Tensor
            Float32 logits of shape ``(B, T)`` on the input device. Each
            entry is an unbounded score whose sigmoid is the Up probability.
            Cycle and bin order match ``X``.
        """
        hidden, _ = self.recurrent(X)  # Shape (B, T, H)
        hidden = self.output_dropout(hidden)  # Shape (B, T, H)
        return self.output(hidden).squeeze(-1)  # Shape (B, T)

    def forward(self, X):
        """Produce an Up probability at every observed bin.

        Parameters
        ----------
        X : torch.Tensor
            Float32 inputs of shape ``(B, T, 5)`` in ``FEATURE_NAMES`` order,
            on the same device as the model. B counts cycles; T counts
            consecutive completed bins from opening, normally 30.

        Returns
        -------
        torch.Tensor
            Float32 Up probabilities of shape ``(B, T)`` on the input device.
            Cycle and bin order match ``X``. Each column uses only that cycle's
            observations through that bin.
        """

        return self.logits(X).sigmoid()  # Shape (B, T)
