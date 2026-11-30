"""Save ``figures/neuron_activations.pdf`` and print bin-29 neuron response statistics.

Plot signed activations against cumulative return for all cycles. Print the
readout, response statistics, and correlations before and after subtracting
the return-bin median activation. Near the open, compare neuron 1, outcomes,
and saved forecasts across forecast-bin log-notional quartiles, with separate
quartiles within each realized-volatility tercile.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.brownian import BrownianBaseline
from research.common import PLOT_STYLE, load_results, select_configuration, select_seed

# Later bins reduce tanh saturation. Bin 30 is the full-cycle sanity check.
FORECAST_BIN = 29
RETURN_BINS = 40


def switching_point(bin_returns, bin_activations):
    """Find the interpolated zero crossing closest to zero return.

    Parameters
    ----------
    bin_returns : numpy.ndarray
        Median cumulative return in basis points in each return bin, sorted
        in ascending order.
    bin_activations : numpy.ndarray
        Median signed activation of one neuron in the same bins.

    Returns
    -------
    float or None
        Crossing in basis points, or None if the curve never reaches zero.
    """
    left, right = bin_activations[:-1], bin_activations[1:]
    changes = left * right < 0
    fraction = -left[changes] / (right[changes] - left[changes])
    crossings = np.concatenate((
        bin_returns[bin_activations == 0],
        bin_returns[:-1][changes] + fraction * np.diff(bin_returns)[changes],
    ))
    if crossings.size:
        return float(crossings[np.abs(crossings).argmin()])
    return None


def plot_responses(returns, signed_activations, weights, bin_returns, bin_activations, path):
    """Save signed activation scatterplots and binned median response curves.

    Parameters
    ----------
    returns : numpy.ndarray
        Cumulative return at the forecast bin in basis points for each cycle.
    signed_activations : numpy.ndarray
        Array of shape ``(cycles, neurons)`` oriented so positive values
        contribute to a higher Up logit.
    weights : numpy.ndarray
        Readout weight for each neuron, in model order.
    bin_returns : numpy.ndarray
        Median cumulative return in basis points in each equal-count bin.
    bin_activations : numpy.ndarray
        Median signed activation in each bin, of shape ``(bins, neurons)``.
    path : pathlib.Path
        Output PDF path.
    """
    fig, axes = plt.subplots(
        1, len(weights), figsize=(6.5, 1.9), sharex=True, sharey=True, layout="constrained",
    )
    for neuron, (ax, weight) in enumerate(zip(axes, weights)):
        ax.scatter(
            returns, signed_activations[:, neuron], color="#0072B2", s=2,
            alpha=0.09, linewidths=0, rasterized=True,
        )
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.axvline(0, color="#bbbbbb", linewidth=0.5)
        ax.axhline(0, color="#bbbbbb", linewidth=0.5)
        ax.plot(bin_returns, bin_activations[:, neuron], color="#D55E00", linewidth=1.25)
        ax.set(title=f"Neuron {neuron + 1} (w = {weight:+.2f})", xlabel="Cumulative return (bp)")
    axes[0].set(
        ylabel="Signed activation", xlim=(-50, 50), xticks=[-40, -20, 0, 20, 40],
        ylim=(-1.05, 1.05), yticks=[-1, -0.5, 0, 0.5, 1],
    )
    fig.savefig(path, dpi=300)
    plt.close(fig)


def print_notional_comparison(returns, volatility, log_notional, residual, activation, outcomes_and_forecasts):
    """Print neuron 1's residual correlation and log-notional quartile comparisons.

    Parameters
    ----------
    returns : numpy.ndarray
        Cumulative return at the forecast bin in basis points for each cycle.
    volatility : numpy.ndarray
        Realized volatility through the forecast bin for each cycle.
    log_notional : numpy.ndarray
        Standardized log total USDT notional at the forecast bin for each cycle.
    residual : numpy.ndarray
        Neuron 1's signed activation minus its return-bin median.
    activation : numpy.ndarray
        Neuron 1's signed activation at the forecast bin for each cycle.
    outcomes_and_forecasts : numpy.ndarray
        Up outcomes and saved RNN and Brownian Up probabilities in three columns.
    """
    print(f"\nBin {FORECAST_BIN} trading near the open (standardized log total USDT notional)")
    print("Log-notional quartiles are computed within each window and within each volatility tercile.")
    windows = (
        ("Just above the open (0 < r ≤ 5 bp)", 0, 5),
        ("Just below the open (−5 < r ≤ 0 bp)", -5, 0),
    )
    for label, lower, upper in windows:
        window = np.flatnonzero((returns > lower) & (returns <= upper))
        window_residual, window_notional = residual[window], log_notional[window]
        correlation = "n/a"
        if window.size and np.ptp(window_residual) > 0 and np.ptp(window_notional) > 0:
            correlation = f"{np.corrcoef(window_residual, window_notional)[0, 1]:+.3f}"
        print(f"\n{label}")
        print(f"Cycles = {window.size:,} | Pearson r(neuron 1 return residual, log notional) = {correlation}")
        if not window.size:
            continue

        vol_cutoffs = np.quantile(volatility[window], (1 / 3, 2 / 3))
        terciles = np.digitize(volatility[window], vol_cutoffs, right=True)
        strata = [("All", window)] + [
            (name, window[terciles == tercile]) for tercile, name in enumerate(("Low", "Middle", "High"))
        ]
        print(
            f"{'Volatility':<10} {'Notional':<15} {'n':>6} {'Up share':>8}"
            f" {'RNN':>7} {'Brownian':>9} {'Median signed activation':>24}"
        )
        for stratum, indices in strata:
            if not indices.size:
                continue
            values = log_notional[indices]
            low, high = np.quantile(values, (0.25, 0.75))
            for group, mask in (("Top quartile", values >= high), ("Bottom quartile", values <= low)):
                members = indices[mask]
                up, rnn, brownian = outcomes_and_forecasts[members].mean(axis=0)
                median = f" {np.median(activation[members]):+24.3f}" if stratum == "All" else ""
                print(
                    f"{stratum:<10} {group:<15} {members.size:6,} {up:8.3f}"
                    f" {rnn:7.3f} {brownian:9.3f}{median}"
                )


@torch.no_grad()
def main():
    """Print response and return-adjusted statistics, then save the bin-29 figure."""
    torch.set_num_threads(1)
    results = load_results()
    config, *_ = select_configuration(results)
    seed = select_seed(results["training"], config)
    model = results["models"][(*config, seed)].eval()
    weights = model.output.weight[0]
    print(f"Selected seed = {seed}")
    print("Readout weights (neuron order) = " + ", ".join(f"{weight:+.6f}" for weight in weights))
    print(f"Readout bias = {model.output.bias.item():+.6f}")

    splits = ("train", "val", "test")
    X = torch.cat([results["batches"][split]["X"] for split in splits])
    hidden, _ = model.recurrent(X)
    signed_activations = (weights.sign() * hidden[:, FORECAST_BIN - 1]).numpy()
    return_history = X[:, :FORECAST_BIN, 3] * (results["scaling"]["return_rms"] * 1e4)
    returns = return_history[:, -1].numpy()
    # Include the move from opening to bin 1, as in the Brownian baseline.
    increments = torch.diff(return_history, dim=1, prepend=torch.zeros_like(return_history[:, :1]))
    volatility = increments.std(dim=1, correction=1).numpy()
    brownian = BrownianBaseline()(X)[:, FORECAST_BIN - 1]
    # Forecasts of exactly 0 or 1 would give infinite z-scores.
    brownian_z = torch.special.ndtri(brownian.clamp(1e-6, 1 - 1e-6))
    # Clip Brownian z to ±6 for the Pearson correlations.
    predictors = np.stack((returns, np.sign(returns), brownian_z.clamp(-6, 6).numpy(), volatility))
    correlations = np.corrcoef(signed_activations.T, predictors)[:len(weights), len(weights):]

    return_bins = [
        indices for indices in np.array_split(np.argsort(returns, kind="stable"), RETURN_BINS)
        if indices.size
    ]
    bin_returns = np.array([np.median(returns[indices]) for indices in return_bins])
    bin_activations = np.array([np.median(signed_activations[indices], axis=0) for indices in return_bins])
    saturation = (np.abs(signed_activations) > 0.999).mean(axis=0)

    print(f"\nBin {FORECAST_BIN} neuron response ({len(returns):,} cycles)")
    print(
        f"{'Neuron':<6} {'Switch (bp)':>11} {'|a| > 0.999':>11}"
        f" {'r(Return)':>10} {'r(Sign)':>9} {'r(Brownian z)':>14} {'r(Volatility)':>14}"
    )
    for neuron, (activation, share, row) in enumerate(
        zip(bin_activations.T, saturation, correlations), start=1,
    ):
        crossing = switching_point(bin_returns, activation)
        switch = f"{crossing:+.2f}" if crossing is not None else "n/a"
        print(
            f"{neuron:<6} {switch:>11} {share:11.1%}"
            f" {row[0]:+10.3f} {row[1]:+9.3f} {row[2]:+14.3f} {row[3]:+14.3f}"
        )

    residuals = np.empty_like(signed_activations)
    for indices, median in zip(return_bins, bin_activations):
        residuals[indices] = signed_activations[indices] - median
    return_r2 = 1 - residuals.var(axis=0) / signed_activations.var(axis=0)

    # The first three input channels are log trade count, log notional, and imbalance.
    forecast_inputs = X[:, FORECAST_BIN - 1, :3].numpy()
    other_predictors = np.vstack((forecast_inputs.T, increments[:, -1].numpy(), volatility))
    raw_correlations = np.corrcoef(signed_activations.T, other_predictors)[:len(weights), len(weights):]
    residual_correlations = np.corrcoef(residuals.T, other_predictors)[:len(weights), len(weights):]

    print("\nCumulative return R² and Pearson correlations (raw / residual)")
    print(
        f"{'Neuron':<6} {'R²':>6} {'Log trade count (std)':>21} {'Log notional (std)':>21}"
        f" {'Trade imbalance':>21} {'10 s return (bp)':>21} {'Realized vol.':>21}"
    )
    for neuron, (r2, raw_row, residual_row) in enumerate(
        zip(return_r2, raw_correlations, residual_correlations), start=1,
    ):
        pairs = (f"{raw:+.3f} / {residual:+.3f}" for raw, residual in zip(raw_row, residual_row))
        print(f"{neuron:<6} {r2:6.3f}" + "".join(f" {pair:>21}" for pair in pairs))

    outcomes = torch.cat([results["batches"][split]["y"] for split in splits]).numpy()
    forecast_column = FORECAST_BIN - 24  # Saved forecasts start at bin 24.
    saved_forecasts = results["forecasts"]
    rnn_forecasts, brownian_forecasts = (
        torch.cat([saved_forecasts[key][split][:, forecast_column] for split in splits]).numpy()
        for key in ((*config, seed), ("brownian",))
    )
    print_notional_comparison(
        returns, volatility, forecast_inputs[:, 1], residuals[:, 0], signed_activations[:, 0],
        np.column_stack((outcomes, rnn_forecasts, brownian_forecasts)),
    )

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        plot_responses(
            returns, signed_activations, weights.numpy(), bin_returns, bin_activations,
            output_dir / "neuron_activations.pdf",
        )


if __name__ == "__main__":
    main()
