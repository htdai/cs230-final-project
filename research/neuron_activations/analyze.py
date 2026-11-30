"""Save ``figures/neuron_activations.pdf`` and print bin-29 neuron response statistics.

Plot signed activations against cumulative return for all cycles and show
mean activations at mean returns for the equal-count return bins. Print the readout,
response statistics, the share of Up outcomes beyond the switching points of
neurons 2 and 3, and correlations before and after subtracting each bin's mean
activation.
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


def switching_point(group_returns, group_activations):
    """Find the interpolated zero crossing closest to zero return.

    Parameters
    ----------
    group_returns : numpy.ndarray
        Mean cumulative return in basis points in each return bin, sorted
        in ascending order.
    group_activations : numpy.ndarray
        Mean signed activation of one neuron in the same groups.

    Returns
    -------
    float or None
        Crossing in basis points, or None if the curve never reaches zero.
    """
    left, right = group_activations[:-1], group_activations[1:]
    changes = left * right < 0
    fraction = -left[changes] / (right[changes] - left[changes])
    crossings = np.concatenate((
        group_returns[group_activations == 0],
        group_returns[:-1][changes] + fraction * np.diff(group_returns)[changes],
    ))
    if crossings.size:
        return float(crossings[np.abs(crossings).argmin()])
    return None


def plot_responses(returns, signed_activations, weights, group_returns, group_activations, path):
    """Save signed activation scatterplots and return-group mean response curves.

    Parameters
    ----------
    returns : numpy.ndarray
        Cumulative return at the forecast bin in basis points for each cycle.
    signed_activations : numpy.ndarray
        Array of shape ``(cycles, neurons)`` oriented so positive values
        contribute to a higher Up logit.
    weights : numpy.ndarray
        Readout weight for each neuron, in model order.
    group_returns : numpy.ndarray
        Mean cumulative return in basis points in each return bin.
    group_activations : numpy.ndarray
        Mean signed activation in each group, of shape ``(groups, neurons)``.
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
        ax.plot(group_returns, group_activations[:, neuron], color="#D55E00", linewidth=1.25)
        ax.set(title=f"Neuron {neuron + 1} (|w| = {abs(weight):.2f})", xlabel="Cumulative return (bp)")
    axes[0].set(
        ylabel="Signed activation", xlim=(-50, 50), xticks=[-40, -20, 0, 20, 40],
        ylim=(-1.05, 1.05), yticks=[-1, -0.5, 0, 0.5, 1],
    )
    fig.savefig(path, dpi=300)
    plt.close(fig)


@torch.no_grad()
def main():
    """Print neuron responses and raw and residual correlations, then save the figure."""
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

    return_groups = [
        indices for indices in np.array_split(np.argsort(returns, kind="stable"), RETURN_BINS)
        if indices.size
    ]
    group_sizes = [indices.size for indices in return_groups]
    group_returns = np.array([returns[indices].mean() for indices in return_groups])
    group_activations = np.array([signed_activations[indices].mean(axis=0) for indices in return_groups])
    saturation = (np.abs(signed_activations) > 0.999).mean(axis=0)

    print(f"\nBin {FORECAST_BIN} neuron response ({len(returns):,} cycles)")
    print(f"{len(return_groups)} equal-count return bins ({min(group_sizes)} to {max(group_sizes)} cycles each)")
    print(
        f"{'Neuron':<6} {'Switch (bp)':>11} {'|a| > 0.999':>11}"
        f" {'r(Return)':>10} {'r(Sign)':>9} {'r(Brownian z)':>14} {'r(Volatility)':>14}"
    )
    crossings = []
    for neuron, (activation, share, row) in enumerate(
        zip(group_activations.T, saturation, correlations), start=1,
    ):
        crossing = switching_point(group_returns, activation)
        crossings.append(crossing)
        switch = f"{crossing:+.2f}" if crossing is not None else "n/a"
        print(
            f"{neuron:<6} {switch:>11} {share:11.1%}"
            f" {row[0]:+10.3f} {row[1]:+9.3f} {row[2]:+14.3f} {row[3]:+14.3f}"
        )

    # Outcomes beyond the switching points of neurons 2 (fall) and 3 (rise).
    outcomes = torch.cat([results["batches"][split]["y"] for split in splits]).numpy()
    fall, rise = returns < crossings[1], returns > crossings[2]
    for label, mask in (
        (f"Return below neuron 2's switch ({crossings[1]:+.2f} bp)", fall),
        (f"Return above neuron 3's switch ({crossings[2]:+.2f} bp)", rise),
        ("Return between the two switches", ~fall & ~rise),
    ):
        print(f"{label}: {mask.mean():.1%} of cycles, Up share {outcomes[mask].mean():.3f}")

    residuals = np.empty_like(signed_activations)
    for indices, mean in zip(return_groups, group_activations):
        residuals[indices] = signed_activations[indices] - mean
    centered_activations = signed_activations - signed_activations.mean(axis=0)
    # With group means, this is exactly the share of variance explained by the equal-count return bins.
    return_r2 = 1 - np.square(residuals).sum(axis=0) / np.square(centered_activations).sum(axis=0)

    # The first three input channels are log trade count, log notional, and imbalance.
    forecast_inputs = X[:, FORECAST_BIN - 1, :3].numpy()
    other_predictors = np.vstack((forecast_inputs.T, increments[:, -1].numpy(), volatility))
    raw_correlations = np.corrcoef(signed_activations.T, other_predictors)[:len(weights), len(weights):]
    residual_correlations = np.corrcoef(residuals.T, other_predictors)[:len(weights), len(weights):]

    print("\nReturn-group R² and Pearson correlations (raw / residual)")
    print(
        f"{'Neuron':<6} {'R²':>6} {'Log trade count (std)':>21} {'Log notional (std)':>21}"
        f" {'Trade imbalance':>21} {'10 s return (bp)':>21} {'Realized vol.':>21}"
    )
    for neuron, (r2, raw_row, residual_row) in enumerate(
        zip(return_r2, raw_correlations, residual_correlations), start=1,
    ):
        pairs = (f"{raw:+.3f} / {residual:+.3f}" for raw, residual in zip(raw_row, residual_row))
        print(f"{neuron:<6} {r2:6.3f}" + "".join(f" {pair:>21}" for pair in pairs))

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        plot_responses(
            returns, signed_activations, weights.numpy(), group_returns, group_activations,
            output_dir / "neuron_activations.pdf",
        )


if __name__ == "__main__":
    main()
