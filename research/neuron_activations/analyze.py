"""Save ``figures/neuron_activations_bin29.pdf`` and print the seed and readout.

Rank cycles by signed activation at bin 29 for each neuron of the selected
RNN and compare feature medians and interquartile ranges through that bin.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch

from research.common import CONFIG_COLUMNS, PLOT_STYLE, load_results, select_configuration

# Later bins reduce tanh saturation. Bin 30 is the full-cycle sanity check.
FORECAST_BIN = 29
COLUMN_TITLES = (
    "Log trade count (std.)", "Log notional (std.)",
    "Trade imbalance", "Cumulative return (bp)",
)
SERIES = (
    ("Top 10% (toward Up)", "#009E73"),
    ("Bottom 10% (toward Down)", "#D55E00"),
)


def select_seed(training, config):
    """Select the seed closest to the median validation BCE.

    Parameters
    ----------
    training : polars.DataFrame
        Validation BCE for each recurrent configuration and seed.
    config : tuple
        Selected configuration in ``CONFIG_COLUMNS`` order.

    Returns
    -------
    int
        Selected seed, breaking ties by the lower seed.
    """
    candidates = training.filter(
        *(pl.col(column) == value for column, value in zip(CONFIG_COLUMNS, config))
    )
    # Bracket the median by the middle losses so ties stay exact.
    loss = pl.col("val_bce")
    return candidates.filter(
        loss.is_between(
            loss.quantile(0.5, interpolation="lower"),
            loss.quantile(0.5, interpolation="higher"),
        )
    )["seed"].min()


def plot_activations(features, signed_activations, weights, path):
    """Save median and interquartile feature histories by activation decile.

    Parameters
    ----------
    features : numpy.ndarray
        Input features of shape ``(cycles, FORECAST_BIN, 4)`` through the
        forecast bin, with cumulative returns in basis points.
    signed_activations : numpy.ndarray
        Activations at ``FORECAST_BIN`` of shape ``(cycles, neurons)``, signed
        so positive values contribute to a higher Up logit.
    weights : numpy.ndarray
        Readout weight for each neuron.
    path : pathlib.Path
        Output PDF path.
    """
    reference = np.median(features, axis=0)
    bins = np.arange(1, FORECAST_BIN + 1)

    fig, axes = plt.subplots(
        len(weights), len(COLUMN_TITLES), figsize=(6.5, 5.6), sharex=True,
        sharey="col", squeeze=False, layout="constrained",
    )
    for row, weight in enumerate(weights):
        activation = signed_activations[:, row]
        low, high = np.quantile(activation, [0.1, 0.9])
        # Include cycles tied at either decile cutoff.
        summaries = [
            np.quantile(features[mask], [0.25, 0.5, 0.75], axis=0)
            for mask in (activation >= high, activation <= low)
        ]
        for col, ax in enumerate(axes[row]):
            if col >= 2:
                ax.axhline(0, color="#bbbbbb", linewidth=0.5)
            for quartiles, (label, color) in zip(summaries, SERIES):
                lower, median, upper = quartiles[:, :, col]
                ax.fill_between(bins, lower, upper, color=color, alpha=0.25, linewidth=0)
                ax.plot(bins, median, color=color, linewidth=1.25, label=label)
            ax.plot(
                bins, reference[:, col], "--", color="#777777", linewidth=0.75,
                label="All cycles (median)",
            )
            ax.grid(axis="y", color="#dddddd", linewidth=0.5)
            if row == 0:
                ax.set_title(COLUMN_TITLES[col])
        axes[row, 0].set_ylabel(f"Neuron {row + 1}\nw = {weight:+.2f}")
    axes[-1, 0].set(xlim=(1, FORECAST_BIN), xticks=[1, 6, 12, 18, 24, FORECAST_BIN])
    for ax in axes[-1]:
        ax.set_xlabel("Bin")

    fig.suptitle(f"Activation ranked at bin {FORECAST_BIN} ({len(features):,} cycles)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path)
    plt.close(fig)


@torch.no_grad()
def main():
    """Print the selected seed and readout, then save the bin-29 figure."""
    torch.set_num_threads(1)
    results = load_results()
    config, *_ = select_configuration(results)
    seed = select_seed(results["training"], config)
    model = results["models"][(*config, seed)].eval()
    weights = model.output.weight[0]
    print(f"Selected seed = {seed}")
    print("Readout weights (neuron order) = " + ", ".join(f"{weight:+.6f}" for weight in weights))
    print(f"Readout bias = {model.output.bias.item():+.6f}")

    X = torch.cat([results["batches"][split]["X"] for split in ("train", "val", "test")])
    hidden, _ = model.recurrent(X)
    # Orient each activation by its readout sign before ranking cycles.
    signed_activations = (weights.sign() * hidden[:, FORECAST_BIN - 1]).numpy()
    features = X[:, :FORECAST_BIN, :4].numpy().copy()
    # Undo preprocessing's return scale and convert returns to basis points.
    features[..., 3] *= results["scaling"]["return_rms"] * 1e4
    del results

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        plot_activations(
            features, signed_activations, weights.numpy(),
            output_dir / f"neuron_activations_bin{FORECAST_BIN}.pdf",
        )


if __name__ == "__main__":
    main()
