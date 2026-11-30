"""Save the 290-second response curves to ``figures/response_curve.pdf``.

Pool training, validation, and test cycles into 40 equal-count bins of
cumulative return. Plot mean RNN and Brownian Up forecasts and observed Up
shares at each bin's mean return. Print each model's mean absolute gap to
the observed Up share across all 40 bins.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.brownian import RETURN_INDEX
from pipeline import FORECAST_BINS
from research.common import PLOT_STYLE, load_results, select_configuration, select_seed

# Bin 29 (290 seconds) matches the neuron analysis.
FORECAST_BIN = 29
RETURN_BINS = 40


def plot_response(returns, rnn, brownian, outcomes):
    """Plot bin averages and print mean absolute gaps to observed Up shares.

    Each point uses the mean cumulative return of its equal-count bin.
    The gaps are averaged across all return bins.

    Parameters
    ----------
    returns : torch.Tensor
        Cumulative return at the forecast bin in basis points for each cycle.
    rnn, brownian, outcomes : torch.Tensor
        RNN and Brownian Up probabilities and observed outcomes (0 or 1),
        aligned with the pooled returns.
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
    """Pool the saved bin-29 forecasts and outcomes for the response curves."""
    results = load_results()
    configuration, *_ = select_configuration(results)
    seed = select_seed(results["training"], configuration)
    key = (*configuration, seed)
    rnn, brownian = results["forecasts"][key], results["forecasts"][("brownian",)]
    batches, scale = results["batches"], results["scaling"]["return_rms"] * 1e4
    del results

    column = FORECAST_BIN - 1 - FORECAST_BINS.start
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
