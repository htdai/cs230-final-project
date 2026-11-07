"""Brownian baselines with zero or estimated drift for Bitcoin Up outcomes.

Each five-minute cycle contains 30 ten-second bins. Both baselines consume
the inputs from ``prepare_data`` and forecast at each completed bin, using
only observations available by that bin's end. The first forecast is NaN
because one increment cannot estimate diffusion. ``pipeline.py`` retains
forecasts at bins 24 through 30 while supplying the full history.

Examples
--------
Produce both forecasts from the same preprocessed batch::

    from data.preprocess import prepare_data
    from models.brownian import BrownianBaseline

    batches, _ = prepare_data()
    X = batches["test"]["X"]
    zero_drift = BrownianBaseline()(X)
    fitted_drift = BrownianBaseline(estimate_drift=True)(X)
"""

import torch
from torch import nn

from data.preprocess import BINS_PER_CYCLE, FEATURE_NAMES

RETURN_INDEX = FEATURE_NAMES.index("scaled_cumulative_return")
TIME_INDEX = FEATURE_NAMES.index("fraction_remaining")


class BrownianBaseline(nn.Module):
    """Estimate the probability of Up with a Brownian cumulative-return model.

    Parameters
    ----------
    estimate_drift : bool, default=False
        If True, use the sample mean of observed ten-second return increments
        as the drift per bin; otherwise, use zero drift. Both variants use
        the sample standard deviation (``ddof=1``) of these increments for
        the diffusion scale, with one ten-second bin as the time unit.

    Notes
    -----
    There are no trainable parameters or fitting across cycles. Each forecast
    uses only the current cycle's cumulative returns and remaining time;
    trade count, volume, and imbalance do not enter the calculation. Given
    the estimated moments, future bin increments are modeled as independent
    Gaussian variables with a common mean and variance.

    Write ``r`` for the current cumulative return, ``m`` for remaining bins,
    ``mu`` for drift (zero or the sample mean), and ``s`` for the sample
    standard deviation of one-bin increments. The terminal cumulative return
    has conditional mean ``r + m * mu`` and standard deviation ``s * sqrt(m)``.
    For positive remaining time and diffusion, the Up probability is
    ``Phi((r + m * mu) / (s * sqrt(m)))``, where ``Phi`` is the standard normal
    CDF. The common return scale applied by preprocessing cancels in this
    ratio, so unscaled prices are not needed.

    The first bin receives NaN because a sample standard deviation
    requires at least two increments. With zero estimated diffusion, a positive
    projected return receives 1, a negative return receives 0, and a zero
    return receives 0.5 while time remains.

    At zero time remaining, the output is the indicator of a nonnegative
    Binance return. This prediction is evaluated against the official
    Polymarket outcome, which can differ because settlement uses a different
    price source.
    """

    def __init__(self, estimate_drift=False):
        """Initialize whether each forecast estimates drift from its prefix."""
        super().__init__()
        self.estimate_drift = estimate_drift

    def forward(self, X):
        """Produce an Up probability at every observed bin.

        Parameters
        ----------
        X : torch.Tensor
            Float32 inputs of shape ``(B, T, 5)`` in ``FEATURE_NAMES`` order,
            where B counts cycles and T counts consecutive completed bins
            from cycle opening (1 to 30). ``prepare_data`` supplies
            ``(B, 30, 5)``. You can also pass only the first T bins, for
            example ``X[:, :24, :]``, keeping their original remaining-time
            values. The model uses
            ``scaled_cumulative_return`` (relative to the opening price,
            scaled without centering) and ``fraction_remaining`` (seconds
            to cycle end divided by 300).

        Returns
        -------
        torch.Tensor
            Float32 Up probabilities of shape ``(B, T)`` on the input device,
            with NaN in the first column. Cycle and bin order match ``X``.
            Each column uses only that cycle's observations through that bin.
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
        final_mean = cumulative_return  # Shape (B, T)
        if self.estimate_drift:
            # r + m * (r / n) = r * (30 / n), since n + m = 30.
            final_mean = cumulative_return * (
                BINS_PER_CYCLE / observed_bins
            )  # Shape (B, T)
        final_std = (increment_var * remaining_bins).sqrt()  # Shape (B, T)

        # Avoid division by zero; a zero projected return then gives 0.5.
        z = final_mean / final_std.clamp_min(torch.finfo(X.dtype).tiny)  # Shape (B, T)
        probabilities = torch.special.ndtr(z)  # Shape (B, T)

        # At cycle end, predict Up for a nonnegative Binance return, including ties.
        endpoint = (cumulative_return >= 0).to(X.dtype)  # Shape (B, T)
        return torch.where(remaining_bins == 0, endpoint, probabilities)  # Shape (B, T)
