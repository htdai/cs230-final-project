"""Plot input histories for the strongest activations of each RNN neuron.

Rank cycles by signed activation at each forecast bin and compare feature
medians and interquartile ranges through that bin.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import torch

import pipeline

# Smallest recurrent configuration within 0.001 of the best mean validation BCE.
CONFIG = ("rnn", 4, 2, 0.0, 0.0, 0.1, 100)
COLUMN_TITLES = (
    "Log trade count (std.)", "Log notional (std.)",
    "Trade imbalance", "Cumulative return (bp)",
)
SERIES = (
    ("Top 10% (toward Up)", "#009E73"),
    ("Bottom 10% (toward Down)", "#D55E00"),
)


def select_seed(training):
    """Select the seed closest to the median validation BCE.

    Parameters
    ----------
    training : polars.DataFrame
        Validation BCE for each recurrent configuration and seed.

    Returns
    -------
    int
        Selected seed, breaking ties by the lower seed.
    """
    candidates = training.filter(
        *(pl.col(column) == value for column, value in zip(pipeline.MODEL_COLUMNS[:-1], CONFIG))
    )
    # The middle losses are equally close to the median.
    loss = pl.col("val_bce")
    return candidates.filter(
        loss.is_between(
            loss.quantile(0.5, interpolation="lower"),
            loss.quantile(0.5, interpolation="higher"),
        )
    )["seed"].min()


def plot_activations(features, activations, weights, bin_number, path):
    """Save the feature histories grouped by neuron activation at one bin.

    Parameters
    ----------
    features : numpy.ndarray
        Plotted features of shape (cycles, bins, 4), with returns in basis points.
    activations : numpy.ndarray
        Signed activations of shape (cycles, bins, neurons).
    weights : numpy.ndarray
        Readout weight for each neuron.
    bin_number : int
        One-based bin used to rank activations and end each history.
    path : pathlib.Path
        Output PDF path.
    """
    observed = features[:, :bin_number]
    reference = np.median(observed, axis=0)
    bins = np.arange(1, bin_number + 1)
    ticks = [1, 6, 12, 18, 24]
    if bin_number > 24:
        ticks.append(bin_number)

    fig, axes = plt.subplots(
        4, 4, figsize=(6.5, 5.6), sharex=True, sharey="col", layout="constrained",
    )
    for row, weight in enumerate(weights):
        activation = activations[:, bin_number - 1, row]
        low, high = np.quantile(activation, [0.1, 0.9])
        summaries = [
            np.quantile(observed[mask], [0.25, 0.5, 0.75], axis=0)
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
    axes[-1, 0].set(xlim=(1, bin_number), xticks=ticks)
    for ax in axes[-1]:
        ax.set_xlabel("Bin")
        if 24 < bin_number < 27:
            # Align the two closest tick labels away from each other.
            penultimate, last = ax.get_xticklabels()[-2:]
            penultimate.set_ha("right")
            last.set_ha("left")

    fig.suptitle(f"Activation ranked at bin {bin_number} ({len(features):,} cycles)", fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path)
    plt.close(fig)


@torch.no_grad()
def main():
    """Load the selected RNN and write one activation figure per forecast bin."""
    torch.set_num_threads(1)
    path = pipeline.RESEARCH_DIR / "results.pt"
    results = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    seed = select_seed(results["training"])
    print(f"Selected seed: {seed}", flush=True)
    model = results["models"][(*CONFIG, seed)].eval()
    X = torch.cat([results["batches"][split]["X"] for split in ("train", "val", "test")])
    hidden, _ = model.recurrent(X)
    weights = model.output.weight[0]
    activations = (weights.sign() * hidden).numpy()
    features = X[..., :4].numpy().copy()
    features[..., 3] *= results["scaling"]["return_rms"] * 1e4
    del results

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    with plt.rc_context(
        {
            "font.family": "serif",
            "font.serif": ["STIXGeneral", "Nimbus Roman", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
        }
    ):
        for bin_number in range(24, 31):
            plot_activations(
                features, activations, weights.numpy(), bin_number,
                output_dir / f"neuron_activations_bin{bin_number}.pdf",
            )


if __name__ == "__main__":
    main()
