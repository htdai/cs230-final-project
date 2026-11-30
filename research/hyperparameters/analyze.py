"""Plot training and validation scores across the recurrent-model grid.

Each point shows the configuration with the lowest mean validation binary
cross-entropy at that hyperparameter value. Error bars span the minimum and
maximum across seeds.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import torch

import pipeline

MODELS = ("rnn", "gru", "lstm")
CONFIG_COLUMNS = pipeline.MODEL_COLUMNS[:-1]
SEED_COLUMNS = (*pipeline.MODEL_COLUMNS, "split")
HYPERPARAMETERS = pipeline.MODEL_COLUMNS[1:6]
COLUMN_TITLES = (
    "Hidden size", "Layers", "Inter-layer dropout", "Output dropout", "Learning rate",
)
METRIC_TITLES = {"bce": "BCE loss ↓", "brier": "Brier score ↓"}
SERIES = (("train", "Training", "#0072B2"), ("val", "Validation", "#D55E00"))


@torch.no_grad()
def score_seeds(results):
    """Compute BCE and average Brier scores over the forecast bins.

    Parameters
    ----------
    results : dict
        Saved pipeline results with memory-mapped forecasts and outcomes.

    Returns
    -------
    polars.DataFrame
        One row per recurrent configuration, seed, and training or
        validation split with columns ``bce`` and ``brier``.
    """
    outcomes = {split: results["batches"][split]["y"][:, None] for split, _, _ in SERIES}
    brier = (
        results["metrics"]
        .filter(pl.col("model").is_in(MODELS), pl.col("split").is_in(list(outcomes)))
        .group_by(*SEED_COLUMNS)
        .agg(pl.col("brier").mean())
    )
    rows = []
    for key, forecasts in results["forecasts"].items():
        if key == ("brownian",):
            continue
        for split, outcome in outcomes.items():
            probabilities = forecasts[split]
            loss = torch.nn.functional.binary_cross_entropy(
                probabilities, outcome.expand_as(probabilities)
            )
            rows.append((*key, split, loss.item()))
    schema = {**brier.select(*SEED_COLUMNS).schema, "bce": pl.Float64}
    bce = pl.DataFrame(rows, schema=schema, orient="row")
    return brier.join(bce, on=SEED_COLUMNS, validate="1:1")


def profile_grid(metrics):
    """Select configurations by mean validation BCE.

    Parameters
    ----------
    metrics : polars.DataFrame
        Scores for each configuration, seed, and split from ``score_seeds``.

    Returns
    -------
    dict of str to polars.DataFrame
        One table per hyperparameter, with training and validation scores
        for each architecture and value, sorted by hyperparameter value.
        Each metric has a seed mean and extrema with suffixes ``_min`` and
        ``_max``. Error bars span the minimum and maximum across seeds.
    """
    scores = metrics.group_by(*CONFIG_COLUMNS, "split").agg(
        pl.col(*METRIC_TITLES).mean(),
        pl.col(*METRIC_TITLES).min().name.suffix("_min"),
        pl.col(*METRIC_TITLES).max().name.suffix("_max"),
    )
    validation = scores.filter(pl.col("split") == "val").sort("bce", *CONFIG_COLUMNS)
    return {
        parameter: (
            validation.unique(subset=["model", parameter], keep="first")
            .select(*CONFIG_COLUMNS)
            .join(scores, on=CONFIG_COLUMNS)
            .sort(parameter)
        )
        for parameter in HYPERPARAMETERS
    }


def plot_profiles(profiles, metric, path):
    """Save a grid of training and validation profiles for one metric.

    Error bars span the minimum and maximum across seeds.

    Parameters
    ----------
    profiles : dict of str to polars.DataFrame
        Selected configuration scores from ``profile_grid``.
    metric : str
        Metric column in ``METRIC_TITLES``.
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
            mean = scores[metric]
            yerr = [mean - scores[f"{metric}_min"], scores[f"{metric}_max"] - mean]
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

    fig.suptitle(METRIC_TITLES[metric], fontsize=8)
    handles = axes[0, 0].get_legend_handles_labels()[0] + twins[0].get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def main():
    """Score the saved forecasts and write two profile figures."""
    # Each BCE calculation is small enough to benefit from one CPU thread.
    torch.set_num_threads(1)
    path = pipeline.RESEARCH_DIR / "results.pt"
    results = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    profiles = profile_grid(score_seeds(results))
    del results
    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(exist_ok=True)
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
        for metric in METRIC_TITLES:
            plot_profiles(profiles, metric, output_dir / f"hyperparameters_{metric}.pdf")


if __name__ == "__main__":
    main()
