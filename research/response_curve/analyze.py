"""Save bin-29 forecasts by return to ``figures/response_curve.pdf``.

Print test Brier scores and mean absolute gaps across all pooled equal-count return bins.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch
from torch.special import ndtri

from models.brownian import RETURN_INDEX
from research.common import PLOT_STYLE, load_results, select_configuration, select_seed

# Bin 29 (290 seconds) matches the neuron analysis.
FORECAST_BIN = 29
RETURN_BINS = 40
RETURN_KNOTS = (-20, -10, -5, -2, 0, 2, 5, 10, 20)


def design_matrices(X, z, bin_number, return_scale):
    """Build the three logistic regression designs for one forecast bin.

    Parameters
    ----------
    X, z : torch.Tensor
        Cycle inputs in ``FEATURE_NAMES`` order, and one Brownian score per cycle.
    bin_number : int
        One-based forecast bin between 24 and 29.
    return_scale : float
        Multiplier converting scaled cumulative returns to basis points.

    Returns
    -------
    tuple of torch.Tensor
        Float64 designs for same inputs, added path shape, and added trading.
    """
    history = X[:, :bin_number, RETURN_INDEX].double() * return_scale
    r = history[:, -1]
    # Include the move from the open to bin 1 in realized volatility.
    increments = torch.diff(history, dim=1, prepend=torch.zeros_like(history[:, :1]))
    log_vol = (increments.std(dim=1, correction=1) + 1e-8).log()
    hinges = (r[:, None] - r.new_tensor(RETURN_KNOTS)).clamp_min(0) / 10
    same = torch.column_stack((z, z.tanh(), (z / 3).tanh(), r / 10, log_vol, hinges))
    lags = history[:, [bin_number - 1 - lag for lag in (1, 3, 6, 12)]]
    path = torch.column_stack((lags, history.amax(dim=1), history.amin(dim=1))) / 10
    activity = X[:, bin_number - 3:bin_number, :3].double()
    trading = torch.column_stack((activity.flatten(1), activity[:, -1] * (r[:, None] > 0)))
    return same, torch.column_stack((same, path)), torch.column_stack((same, trading))


def fit_predict(train, test, outcomes):
    """Fit a penalized logistic regression and predict test Up probabilities.

    Parameters
    ----------
    train, test : torch.Tensor
        Float64 design matrices in the same feature order, one row per cycle.
    outcomes : torch.Tensor
        Training Up outcomes (0 or 1), aligned with the training rows.

    Returns
    -------
    torch.Tensor
        Fitted Up probabilities in test cycle order.
    """
    center, scale = train.mean(dim=0), train.std(dim=0).clamp_min(1e-12)
    train, test = (train - center) / scale, (test - center) / scale
    weights = train.new_zeros(train.shape[1], requires_grad=True)
    intercept = train.new_zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, intercept], max_iter=2000, line_search_fn="strong_wolfe")
    outcomes = outcomes.double()

    def closure():
        """Evaluate the penalized mean training BCE and update its gradients."""
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(train @ weights + intercept, outcomes)
        loss = loss + 1e-4 * weights.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return (test @ weights + intercept).sigmoid()


def plot_response(returns, rnn, brownian, outcomes):
    """Save pooled response curves at mean returns and print gaps across all equal-count return bins.

    Parameters
    ----------
    returns : torch.Tensor
        Cumulative return at the forecast bin in basis points for each cycle.
    rnn, brownian, outcomes : torch.Tensor
        RNN and Brownian Up forecasts and observed Up outcomes in pooled cycle order.
    """
    returns, rnn, brownian, outcomes = (values.numpy() for values in (returns, rnn, brownian, outcomes))
    return_groups = [
        indices for indices in np.array_split(np.argsort(returns, kind="stable"), RETURN_BINS)
        if indices.size
    ]
    group_returns = np.array([returns[indices].mean() for indices in return_groups])
    observed, recurrent, baseline = (
        np.array([values[indices].mean() for indices in return_groups])
        for values in (outcomes, rnn, brownian)
    )
    fig, ax = plt.subplots(figsize=(3.25, 2.4), layout="constrained")
    ax.axvline(0, color="#bbbbbb", linewidth=0.5)
    xlim = (-15, 15)
    # Keep the circles at probabilities 0 and 1 fully visible.
    visible = (group_returns >= xlim[0]) & (group_returns <= xlim[1])
    ax.plot(
        group_returns[visible], observed[visible], "o", color="black", markersize=3.5,
        markeredgewidth=0.65, markerfacecolor="none", label="Observed Up share",
        zorder=3, clip_on=False,
    )
    ax.plot(group_returns, recurrent, color="#0072B2", linewidth=1.25, label="RNN")
    ax.plot(group_returns, baseline, "--", color="#777777", linewidth=1.25, label="Brownian")
    ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    ax.set(xlabel="Cumulative return (bp)", ylabel="Probability of Up", xlim=xlim, ylim=(0, 1))
    ax.legend(loc="upper left", frameon=False)
    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    fig.savefig(output_dir / "response_curve.pdf")
    plt.close(fig)

    brownian_gap = np.abs(baseline - observed).mean()
    rnn_gap = np.abs(recurrent - observed).mean()
    print(f"\nBin {FORECAST_BIN} response curve by cumulative return ({len(returns):,} cycles)")
    print(f"Mean absolute gap to observed Up share (all {len(return_groups)} equal-count return bins)")
    print(f"Brownian {brownian_gap:.4f} | RNN {rnn_gap:.4f}")


def main():
    """Print test Brier scores and save bin-29 response curves by pooled return."""
    torch.set_num_threads(1)
    results = load_results()
    configuration, *_ = select_configuration(results)
    seed = select_seed(results["training"], configuration)
    print(f"Selected seed = {seed}")
    key = (*configuration, seed)
    rnn, brownian = results["forecasts"][key], results["forecasts"][("brownian",)]
    z = {split: ndtri(p.double().clamp(1e-6, 1 - 1e-6)).clamp(-8, 8) for split, p in brownian.items()}
    batches, scale = results["batches"], results["scaling"]["return_rms"] * 1e4
    del results
    bins = range(24, 30)  # The outcome is essentially known at bin 30.
    labels = ("Brownian", "Same inputs", "+ path shape", "+ trading", "RNN")
    rows = []
    # These simple models isolate which inputs close the gap at each bin.
    for bin_number in bins:
        column = bin_number - 24
        train, test = (
            design_matrices(batches[split]["X"], z[split][:, column], bin_number, scale)
            for split in ("train", "test")
        )
        fitted = [fit_predict(train_X, test_X, batches["train"]["y"]) for train_X, test_X in zip(train, test)]
        forecasts = (brownian["test"][:, column], *fitted, rnn["test"][:, column])
        rows.append([(p - batches["test"]["y"]).square().mean().item() for p in forecasts])
    scores = pl.DataFrame(rows, schema=labels, orient="row")
    means = scores.mean().row(0)
    print("\nTest Brier by forecast bin")
    print(f"{'Bin':<5}" + "".join(f" {label:>12}" for label in labels))
    for label, row in zip((*bins, "Mean"), (*scores.iter_rows(), means)):
        print(f"{label:<5}" + "".join(f" {brier:12.4f}" for brier in row))
    print("\nShare of RNN mean gain over Brownian")
    for label, mean in zip(labels[1:-1], means[1:-1]):
        print(f"{label:<12} {(means[0] - mean) / (means[0] - means[-1]):.2f}")

    column = FORECAST_BIN - 24
    splits = ("train", "val", "test")
    pooled_returns = torch.cat([
        batches[split]["X"][:, FORECAST_BIN - 1, RETURN_INDEX] for split in splits
    ]) * scale
    pooled_rnn = torch.cat([rnn[split][:, column] for split in splits])
    pooled_brownian = torch.cat([brownian[split][:, column] for split in splits])
    pooled_outcomes = torch.cat([batches[split]["y"] for split in splits])
    with plt.rc_context(PLOT_STYLE):
        plot_response(pooled_returns, pooled_rnn, pooled_brownian, pooled_outcomes)


if __name__ == "__main__":
    main()
