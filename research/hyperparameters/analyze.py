"""Save ``hyperparameters_bce.pdf`` and print recurrent-grid BCE summaries.

Each point shows the configuration with the lowest mean validation binary
cross-entropy at that hyperparameter value. Error bars span the minimum and
maximum across seeds. The printed summaries cover the grid size, best
configurations, validation profiles, and median seed ranges.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import torch

from pipeline import MODEL_COLUMNS
from research.common import CONFIG_COLUMNS, PLOT_STYLE, load_results

MODELS = ("rnn", "gru", "lstm")
HYPERPARAMETERS = CONFIG_COLUMNS[1:-1]
COLUMN_TITLES = (
    "Hidden size", "Layers", "Inter-layer dropout", "Output dropout", "Learning rate",
)
SERIES = (("train", "Training", "#0072B2"), ("val", "Validation", "#D55E00"))


@torch.no_grad()
def score_configurations(results):
    """Summarize BCE over seeds for each configuration and split.

    Parameters
    ----------
    results : dict
        Saved pipeline results with forecasts, outcomes, and configuration
        columns from ``training``.

    Returns
    -------
    polars.DataFrame
        One row per recurrent configuration and training or validation split,
        with the seed mean ``bce``, extrema ``bce_min`` and ``bce_max``, and
        number of seeds ``n_seeds``.
    """
    outcomes = {split: results["batches"][split]["y"][:, None] for split, _, _ in SERIES}
    rows = []
    # Score saved probabilities on both splits to reproduce the plotted BCE.
    for key, forecasts in results["forecasts"].items():
        if key == ("brownian",):
            continue
        for split, outcome in outcomes.items():
            probabilities = forecasts[split]
            loss = torch.nn.functional.binary_cross_entropy(
                probabilities, outcome.expand_as(probabilities)
            )
            rows.append((*key, split, loss.item()))
    schema = {
        **results["training"].select(*MODEL_COLUMNS).schema,
        "split": pl.String,
        "bce": pl.Float64,
    }
    return pl.DataFrame(rows, schema=schema, orient="row").group_by(
        *CONFIG_COLUMNS, "split"
    ).agg(
        pl.col("bce").mean(),
        pl.col("bce").min().alias("bce_min"),
        pl.col("bce").max().alias("bce_max"),
        pl.len().alias("n_seeds"),
    )


def profile_grid(scores, validation):
    """Select the lowest-validation-BCE configuration at each grid value.

    Parameters
    ----------
    scores : polars.DataFrame
        Configuration summaries for both splits from ``score_configurations``.
    validation : polars.DataFrame
        Validation rows from ``scores``, sorted by mean BCE and configuration.

    Returns
    -------
    dict of str to polars.DataFrame
        One table per hyperparameter, with training and validation scores
        for the same configuration at each architecture and value, sorted
        by hyperparameter value.
    """
    # Choose by validation loss, then recover both splits for those settings.
    return {
        parameter: (
            validation.unique(subset=["model", parameter], keep="first")
            .select(*CONFIG_COLUMNS)
            .join(scores, on=CONFIG_COLUMNS)
            .sort(parameter)
        )
        for parameter in HYPERPARAMETERS
    }


def print_summary(validation, profiles):
    """Print grid sizes, best configurations, and validation BCE profiles.

    Parameters
    ----------
    validation : polars.DataFrame
        Validation configuration summaries sorted by mean BCE and configuration.
    profiles : dict of str to polars.DataFrame
        Selected configuration scores from ``profile_grid``.

    Notes
    -----
    The median seed range gives equal weight to each distinct configuration
    represented in the figure.
    """
    counts = dict(validation.group_by("model").len().iter_rows())
    configurations = ", ".join(f"{model.upper()} {counts[model]:,}" for model in MODELS)
    seed_counts = ", ".join(str(count) for count in validation["n_seeds"].unique().sort())
    print(
        f"Grid configurations {configurations} | {seed_counts} seeds per configuration"
        f" | {validation['n_seeds'].sum():,} total fits"
    )
    for model in MODELS:
        best = validation.filter(pl.col("model") == model).row(0, named=True)
        settings = ", ".join(f"{key}={best[key]:g}" for key in CONFIG_COLUMNS[1:])
        print(
            f"Best {model.upper()} validation BCE={best['bce']:.4f}, "
            f"seed range={best['bce_max'] - best['bce_min']:.4f} ({settings})"
        )

    print("Best mean validation BCE by hyperparameter value")
    print(f"{'Hyperparameter':<22} {'Value':>6} {'RNN':>8} {'GRU':>8} {'LSTM':>8}")
    for parameter, table in profiles.items():
        profile = (
            table.filter(pl.col("split") == "val")
            .pivot(on="model", index=parameter, values="bce")
            .sort(parameter)
            .select(parameter, *MODELS)
        )
        for value, *losses in profile.iter_rows():
            formatted = " ".join(f"{loss:8.4f}" for loss in losses)
            print(f"{parameter:<22} {value:6g} {formatted}")

    medians = dict(
        pl.concat(profiles.values())
        .filter(pl.col("split") == "val")
        .unique(subset=CONFIG_COLUMNS)
        .group_by("model")
        .agg((pl.col("bce_max") - pl.col("bce_min")).median())
        .iter_rows()
    )
    ranges = ", ".join(f"{model.upper()} {medians[model]:.4f}" for model in MODELS)
    print(f"Median validation BCE seed range across plotted configurations ({ranges})")


def plot_profiles(profiles, path):
    """Save the training and validation BCE profiles on twin axes.

    Error bars span the minimum and maximum across seeds.

    Parameters
    ----------
    profiles : dict of str to polars.DataFrame
        Selected configuration scores from ``profile_grid``.
    path : pathlib.Path
        Output PDF path.
    """
    fig, axes = plt.subplots(3, 5, figsize=(6.5, 4.3), sharey=True, layout="constrained")
    twins = [ax.twinx() for ax in axes.flat]
    for twin in twins[1:]:
        twin.sharey(twins[0])
    for index, (ax, twin) in enumerate(zip(axes.flat, twins)):
        row, col = divmod(index, len(HYPERPARAMETERS))
        model, parameter = MODELS[row], HYPERPARAMETERS[col]
        panel = profiles[parameter].filter(pl.col("model") == model)
        values = panel[parameter].unique().sort()
        positions = range(len(values))
        for axis, (split, label, color) in zip((ax, twin), SERIES):
            scores = panel.filter(pl.col("split") == split)
            mean = scores["bce"]
            yerr = [mean - scores["bce_min"], scores["bce_max"] - mean]
            axis.errorbar(
                positions, mean, yerr=yerr,
                fmt="o-", color=color, linewidth=1.5, markersize=4,
                markerfacecolor="white", capsize=2, label=label,
            )
            axis.tick_params(axis="y", labelcolor=color)

        twin.spines[["left", "bottom"]].set_visible(False)
        twin.spines["right"].set_visible(True)
        last = col == len(HYPERPARAMETERS) - 1
        twin.tick_params(axis="y", right=last, labelright=last)
        ax.set_xticks(positions, [f"{value:g}" for value in values])
        if parameter == "learning_rate":
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        if row == 0:
            ax.set_title(COLUMN_TITLES[col])
        if col == 0:
            ax.set_ylabel(model.upper())

    fig.suptitle("BCE loss ↓", fontsize=8)
    handles = axes[0, 0].get_legend_handles_labels()[0] + twins[0].get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def main():
    """Score the saved forecasts, print BCE summaries, and write the profile PDF."""
    # Each BCE calculation is small enough to benefit from one CPU thread.
    torch.set_num_threads(1)
    scores = score_configurations(load_results())
    validation = scores.filter(pl.col("split") == "val").sort("bce", *CONFIG_COLUMNS)
    profiles = profile_grid(scores, validation)
    print_summary(validation, profiles)
    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        plot_profiles(profiles, output_dir / "hyperparameters_bce.pdf")


if __name__ == "__main__":
    main()
