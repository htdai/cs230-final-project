"""Brownian probability forecasts for Bitcoin Up outcomes.

Each five-minute cycle contains 30 ten-second bins. The baseline consumes
the inputs from ``prepare_data`` and forecasts at each completed bin, using
only observations available by that bin's end. The first forecast is NaN
because one increment cannot estimate diffusion. ``pipeline.py`` retains
forecasts at bins 24 through 30 while supplying the full history.

Examples
--------
Produce forecasts from a preprocessed batch::

    from data.preprocess import prepare_data
    from models.brownian import BrownianBaseline

    batches, _ = prepare_data()
    X = batches["test"]["X"]
    probabilities = BrownianBaseline()(X)
"""

import torch
from torch import nn

from data.preprocess import BINS_PER_CYCLE, FEATURE_NAMES

RETURN_INDEX = FEATURE_NAMES.index("scaled_cumulative_return")
TIME_INDEX = FEATURE_NAMES.index("fraction_remaining")


class BrownianBaseline(nn.Module):
    """Estimate the probability of Up with a Brownian cumulative-return model.

    The drift per bin is the sample mean of observed ten-second return
    increments. The diffusion scale is their sample standard deviation
    (``ddof=1``), with one ten-second bin as the time unit.

    Notes
    -----
    There are no trainable parameters or fitting across cycles. Each forecast
    uses only the current cycle's cumulative returns and remaining time;
    trade count, volume, and imbalance do not enter the calculation. Given
    the estimated moments, future bin increments are modeled as independent
    Gaussian variables with a common mean and variance.

    Write ``r`` for the current cumulative return, ``m`` for remaining bins,
    ``mu`` for the sample mean drift, and ``s`` for the sample
    standard deviation of one-bin increments. The terminal cumulative return
    has conditional mean ``r + m * mu`` and standard deviation ``s * sqrt(m)``.
    For positive remaining time and diffusion, the Up probability is
    ``Phi((r + m * mu) / (s * sqrt(m)))``, where ``Phi`` is the standard normal
    CDF. The common return scale applied by preprocessing cancels in this
    ratio, so unscaled prices are not needed.

    The first bin receives NaN because a sample standard deviation
    requires at least two increments. With zero estimated diffusion or zero
    time remaining, the Up probability is 1, 0, or 0.5 for a positive,
    negative, or zero projected return, respectively. At cycle end the
    projected return is the final Binance return. An exact Binance tie
    carries no information about the outcome because Polymarket settles
    using Chainlink prices.
    """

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
            observations through that bin. The first column is NaN. At cycle
            end, positive, negative, and zero cumulative returns receive 1,
            0, and 0.5, respectively.
        """

        cumulative_return = X[:, :, RETURN_INDEX]  # Shape (B, T)
        # Recover remaining and observed bin counts from the time feature.
        remaining_bins = (X[:, :, TIME_INDEX] * BINS_PER_CYCLE).round()  # Shape (B, T)
        observed_bins = BINS_PER_CYCLE - remaining_bins  # Shape (B, T)

        # Difference cumulative returns, including the move from opening to bin 1.
        increments = torch.diff(
            cumulative_return,
            dim=1,
            prepend=torch.zeros_like(cumulative_return[:, :1]),  # Shape (B, 1)
        )  # Shape (B, T)
        sum_squared_increments = increments.square().cumsum(dim=1)  # Shape (B, T)

        # Sample variance: (sum(x^2) - sum(x)^2 / n) / (n - 1).
        # The sum of increments is cumulative_return because opening return is zero.
        # Clamp negative roundoff to zero; n=1 gives 0/0, hence NaN.
        increment_var = (
            sum_squared_increments - cumulative_return.square() / observed_bins
        ).clamp_min(0) / (
            observed_bins - 1
        )  # Shape (B, T)
        # r + m * (r / n) = r * (30 / n), since n + m = 30.
        final_mean = cumulative_return * (
            BINS_PER_CYCLE / observed_bins
        )  # Shape (B, T)
        final_std = (increment_var * remaining_bins).sqrt()  # Shape (B, T)

        # At cycle end or with zero diffusion, final_std is 0. Clamping it to the
        # smallest positive float makes z very large in magnitude or exactly 0,
        # so ndtr returns exactly 1, 0, or 0.5 for a positive, negative, or zero
        # projected return.
        z = final_mean / final_std.clamp_min(torch.finfo(X.dtype).tiny)  # Shape (B, T)
        return torch.special.ndtr(z)  # Shape (B, T)
