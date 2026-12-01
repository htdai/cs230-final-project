"""Save bin-29 signed activations to ``figures/neuron_activations.pdf``.

Plot all cycles and their means in 40 equal-count return bins. Print the
selected seed, readout weights and bias, each neuron's switching point and
return-bin R², and the cycle and Up shares below neuron 2's switch and
above neuron 3's switch.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models.brownian import RETURN_INDEX
from research.common import PLOT_STYLE, load_results, select_configuration, select_seed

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
    """Print the readout and bin-29 response statistics and save the figure."""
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
    batches = results["batches"]
    bin_index = FORECAST_BIN - 1
    inputs = torch.cat([batches[split]["X"] for split in splits])
    hidden, _ = model.recurrent(inputs)
    # Positive signed activations raise the Up logit.
    signed_activations = (weights.sign() * hidden[:, bin_index]).numpy()
    scale = results["scaling"]["return_rms"] * 1e4
    returns = (inputs[:, bin_index, RETURN_INDEX] * scale).numpy()

    return_groups = [
        indices for indices in np.array_split(np.argsort(returns, kind="stable"), RETURN_BINS)
        if indices.size
    ]
    group_returns = np.array([returns[indices].mean() for indices in return_groups])
    group_activations = np.array([signed_activations[indices].mean(axis=0) for indices in return_groups])
    # Compare within-bin variation with variation around the overall mean.
    residuals = np.empty_like(signed_activations)
    for indices, mean in zip(return_groups, group_activations):
        residuals[indices] = signed_activations[indices] - mean
    centered_activations = signed_activations - signed_activations.mean(axis=0)
    return_r2 = 1 - np.square(residuals).sum(axis=0) / np.square(centered_activations).sum(axis=0)

    crossings = [switching_point(group_returns, activation) for activation in group_activations.T]
    print(f"\nBin {FORECAST_BIN} neuron response ({len(return_groups)} equal-count return bins)")
    print(f"{'Neuron':<6} {'Switch (bp)':>11} {'R²':>6}")
    for neuron, (crossing, r2) in enumerate(zip(crossings, return_r2), start=1):
        switch = f"{crossing:+.2f}" if crossing is not None else "n/a"
        print(f"{neuron:<6} {switch:>11} {r2:6.3f}")

    outcomes = torch.cat([batches[split]["y"] for split in splits]).numpy()
    for neuron, direction, compare in ((2, "below", np.less), (3, "above", np.greater)):
        crossing = crossings[neuron - 1]
        if crossing is None:
            continue
        mask = compare(returns, crossing)
        print(
            f"Return {direction} neuron {neuron}'s switch ({crossing:+.2f} bp): "
            f"{mask.mean():.1%} of cycles, Up share {outcomes[mask].mean():.3f}"
        )

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        plot_responses(
            returns, signed_activations, weights.numpy(), group_returns, group_activations,
            output_dir / "neuron_activations.pdf",
        )


if __name__ == "__main__":
    main()
