"""Plot training and validation scores across the recurrent-model grid.

Each point shows the configuration with the lowest mean validation Brier
score at that hyperparameter value. Error bars show variation across seeds.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import torch

import pipeline

MODELS = ("rnn", "gru", "lstm")
CONFIG_COLUMNS = pipeline.MODEL_COLUMNS[:-1]
HYPERPARAMETERS = pipeline.MODEL_COLUMNS[1:6]
COLUMN_TITLES = (
    "Hidden size", "Layers", "Inter-layer dropout", "Output dropout", "Learning rate",
)
METRIC_TITLES = {
    "brier": "Brier score ↓",
    "roc_auc": "ROC-AUC ↑",
    "accuracy": "Accuracy (%) ↑",
}
SERIES = (("train", "Training", "#0072B2"), ("val", "Validation", "#D55E00"))


def profile_grid(metrics):
    """Select configurations by validation Brier score.

    Parameters
    ----------
    metrics : polars.DataFrame
        Scores for each configuration, seed, split, and forecast bin.

    Returns
    -------
    dict of str to polars.DataFrame
        One table per hyperparameter, with training and validation scores
        for each architecture and value, sorted by hyperparameter value.
        Each metric has a seed mean and a sample SD with suffix ``_sd``.
    """
    per_seed = (
        metrics.filter(
            pl.col("model").is_in(MODELS), pl.col("split").is_in(("train", "val"))
        )
        .group_by(*pipeline.MODEL_COLUMNS, "split")
        .agg(pl.col(*METRIC_TITLES).mean())
    )
    scores = per_seed.group_by(*CONFIG_COLUMNS, "split").agg(
        pl.col(*METRIC_TITLES).mean(),
        pl.col(*METRIC_TITLES).std().name.suffix("_sd"),
    )
    validation = scores.filter(pl.col("split") == "val").sort("brier", *CONFIG_COLUMNS)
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
    scale = 100 if metric == "accuracy" else 1
    for row, model in enumerate(MODELS):
        for col, (parameter, title) in enumerate(zip(HYPERPARAMETERS, COLUMN_TITLES)):
            ax = axes[row, col]
            panel = profiles[parameter].filter(pl.col("model") == model)
            values = panel[parameter].unique().sort()
            positions = range(len(values))
            for split, label, color in SERIES:
                scores = panel.filter(pl.col("split") == split)
                ax.errorbar(
                    positions, scores[metric] * scale,
                    yerr=scores[f"{metric}_sd"] * scale,
                    fmt="o-", color=color, linewidth=1.5, markersize=4,
                    markerfacecolor="white", capsize=2, label=label,
                )

            ax.set_xticks(positions, [f"{value:g}" for value in values])
            if parameter == "learning_rate":
                plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
            ax.grid(axis="y", color="#dddddd", linewidth=0.5)
            if row == 0:
                ax.set_title(title)
            if col == 0:
                ax.set_ylabel(model.upper())

    fig.suptitle(METRIC_TITLES[metric], fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def main():
    """Load the saved metrics and write the three profile figures."""
    path = pipeline.RESEARCH_DIR / "results.pt"
    metrics = torch.load(path, map_location="cpu", weights_only=False, mmap=True)["metrics"]
    profiles = profile_grid(metrics)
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
