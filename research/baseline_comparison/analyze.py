"""Plot forecast scores by bin for the selected recurrent model and Brownian baseline.

Select the smallest recurrent model within tolerance of the best mean
validation BCE and average its forecast scores across seeds.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl
import torch

import pipeline

CONFIG_COLUMNS = pipeline.MODEL_COLUMNS[:-1]
# Maximum increase over the lowest mean validation BCE.
LOSS_TOLERANCE = 0.001
METRIC_TITLES = {"brier": "Brier score ↓", "roc_auc": "ROC-AUC ↑", "accuracy": "Accuracy (%) ↑"}
SERIES = (
    ("train", "training", "#0072B2"),
    ("val", "validation", "#D55E00"),
    ("test", "test", "#009E73"),
)


def score_bins(training, metrics, models):
    """Score the smallest recurrent configuration within the validation BCE tolerance.

    Parameters
    ----------
    training : polars.DataFrame
        Validation BCE for each recurrent configuration and seed.
    metrics : polars.DataFrame
        Forecast scores for each model, split, bin, and seed.
    models : dict of tuple to torch.nn.Module
        Saved models keyed by configuration and seed in ``pipeline.MODEL_COLUMNS`` order.

    Returns
    -------
    str
        Selected recurrent architecture.
    polars.DataFrame
        Scores by model, split, and one-based bin, with recurrent scores
        averaged across seeds.
    """
    candidates = (
        training.group_by(*CONFIG_COLUMNS)
        .agg(pl.col("val_bce").mean())
        .filter(pl.col("val_bce") <= pl.col("val_bce").min() + LOSS_TOLERANCE)
    )
    parameter_counts = [
        sum(p.numel() for p in models[(*config, 0)].parameters())
        for config in candidates.select(*CONFIG_COLUMNS).iter_rows()
    ]
    selected = (
        candidates.with_columns(n_params=pl.Series(parameter_counts))
        .sort("n_params", "val_bce", *CONFIG_COLUMNS).head(1)
    )
    recurrent = metrics.join(selected, on=CONFIG_COLUMNS, how="semi")
    baseline = metrics.filter(pl.col("model") == "brownian")
    scores = (
        pl.concat([recurrent, baseline])
        .group_by("model", "split", bin=pl.col("bin_index") + 1)
        .agg(pl.col(*METRIC_TITLES).mean()).sort("bin")
    )
    return selected["model"].item(), scores


def plot_scores(model, scores, path):
    """Save the three-panel model comparison.

    Parameters
    ----------
    model : str
        Selected recurrent architecture.
    scores : polars.DataFrame
        Forecast scores by model, split, and bin from ``score_bins``.
    path : pathlib.Path
        Output PDF path.
    """
    models = ((model, model.upper(), "o-"), ("brownian", "Brownian", "o--"))
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.4), layout="constrained")
    for ax, (metric, title) in zip(axes, METRIC_TITLES.items()):
        for split, label, color in SERIES:
            for name, model_label, style in models:
                panel = scores.filter(pl.col("model") == name, pl.col("split") == split)
                values = panel[metric] * 100 if metric == "accuracy" else panel[metric]
                ax.plot(
                    panel["bin"], values, style, color=color, linewidth=1.25,
                    markersize=3.5, markerfacecolor=color if name == model else "white",
                    label=f"{model_label}, {label}",
                )
        ax.set(title=title, xlabel="Bin", xticks=range(24, 31))
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def main():
    """Load the saved scores and write the comparison figure."""
    path = pipeline.RESEARCH_DIR / "results.pt"
    results = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    model, scores = score_bins(results["training"], results["metrics"], results["models"])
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
        plot_scores(model, scores, output_dir / "baseline_comparison.pdf")


if __name__ == "__main__":
    main()
