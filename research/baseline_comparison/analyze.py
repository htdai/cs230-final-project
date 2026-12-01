"""Save test and train/validation comparison PDFs against the Brownian baseline.

Print the selected configuration, its validation BCE and parameter count,
and the forecast scores, Brier reductions, and test call agreement.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

from research.common import CONFIG_COLUMNS, PLOT_STYLE, load_results, select_configuration

METRIC_TITLES = {"brier": "Brier ↓", "roc_auc": "ROC-AUC ↑", "accuracy": "Accuracy (%) ↑"}


def score_bins(recurrent, brownian):
    """Average the selected recurrent model's scores across seeds at each bin.

    Parameters
    ----------
    recurrent : polars.DataFrame
        Saved forecast scores for the selected configuration, with a row
        per split, zero-based bin, and seed.
    brownian : polars.DataFrame
        Saved Brownian scores, with a row per split and zero-based bin.

    Returns
    -------
    polars.DataFrame
        Per-model scores for each split and one-based bin, sorted by bin.
    """
    return (
        pl.concat([recurrent, brownian])
        .group_by("model", "split", bin=pl.col("bin_index") + 1)
        .agg(pl.col(*METRIC_TITLES).mean()).sort("bin")
    )


def print_comparison(scores, model, cycle_counts):
    """Print bin-averaged scores and relative Brier reductions.

    Parameters
    ----------
    scores : polars.DataFrame
        Forecast scores by model, split, and bin from ``score_bins``.
    model : str
        Selected recurrent architecture.
    cycle_counts : dict of str to int
        Number of observed cycles in each split.
    """
    for split, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        split_scores = scores.filter(pl.col("split") == split)
        recurrent = split_scores.filter(pl.col("model") == model)
        brownian = split_scores.filter(pl.col("model") == "brownian")
        model_brier, model_auc, model_acc = recurrent.select(*METRIC_TITLES).mean().row(0)
        base_brier, base_auc, base_acc = brownian.select(*METRIC_TITLES).mean().row(0)
        print(
            f"{label} ({cycle_counts[split]:,} cycles), {model.upper()} vs Brownian "
            f"Brier {model_brier:.4f} vs {base_brier:.4f}, "
            f"ROC-AUC {model_auc:.3f} vs {base_auc:.3f}, "
            f"accuracy {model_acc:.1%} vs {base_acc:.1%}"
        )
        reductions = 1 - recurrent["brier"] / brownian["brier"]
        by_bin = ", ".join(
            f"{bin_number}={reduction:.1%}"
            for bin_number, reduction in zip(recurrent["bin"], reductions)
        )
        print(f"{label} Brier reduction by bin {by_bin}")
        if split == "test":
            # The report compares the two bin-averaged scores in this ratio.
            test_reduction = 1 - model_brier / base_brier
            print(f"Test Brier reduction from bin-averaged scores {test_reduction:.1%}")


def count_seed_bin_losses(recurrent, brownian):
    """Count split, bin and seed cases where the RNN fails to beat Brownian.

    Parameters
    ----------
    recurrent : polars.DataFrame
        Saved forecast scores for the selected configuration, with a row
        per split, zero-based bin, and seed.
    brownian : polars.DataFrame
        Saved Brownian scores, with a row per split and zero-based bin.

    Returns
    -------
    tuple of int
        Cases where the recurrent Brier score is at least Brownian's, and
        all cases.
    """
    paired = recurrent.join(
        brownian.select("split", "bin_index", base="brier"), on=("split", "bin_index")
    )
    return paired.filter(pl.col("brier") >= pl.col("base")).height, paired.height


def test_call_agreement(forecasts, config, seeds):
    """Compare the recurrent and Brownian Up/Down calls on the test set.

    Parameters
    ----------
    forecasts : dict
        Saved Up probabilities keyed by model, with one tensor per split
        of shape ``(cycles, 7)``.
    config : tuple
        Selected configuration in ``CONFIG_COLUMNS`` order.
    seeds : sequence of int
        Seeds available for the selected configuration.

    Returns
    -------
    float
        Fraction of matching calls across test cycles, bins, and seeds.
        A probability of 0.5 or greater is an Up call.
    """
    brownian_up = forecasts[("brownian",)]["test"] >= 0.5
    matches = 0
    for seed in seeds:
        recurrent_up = forecasts[(*config, seed)]["test"] >= 0.5
        matches += (recurrent_up == brownian_up).sum().item()
    return matches / (len(seeds) * brownian_up.numel())


def plot_scores(model, scores, path, *, splits, figsize):
    """Save a model comparison with one row per split and one column per metric.

    Parameters
    ----------
    model : str
        Selected recurrent architecture.
    scores : polars.DataFrame
        Forecast scores by model, split, and bin from ``score_bins``.
    path : pathlib.Path
        Output PDF path.
    splits : dict of str to str
        Split keys in row order, mapped to left-axis labels.
    figsize : tuple of float
        Figure width and height in inches.
    """
    models = (
        (model, model.upper(), "o-", "#0072B2", "#0072B2"),
        ("brownian", "Brownian", "o--", "#777777", "white"),
    )
    fig, axes = plt.subplots(
        len(splits), len(METRIC_TITLES), figsize=figsize, sharex="col", sharey="col",
        squeeze=False, layout="constrained",
    )
    for row, (split, row_label) in zip(axes, splits.items()):
        split_scores = scores.filter(pl.col("split") == split)
        for name, label, style, color, marker_face in models:
            panel = split_scores.filter(pl.col("model") == name)
            for ax, metric in zip(row, METRIC_TITLES):
                values = panel[metric] * 100 if metric == "accuracy" else panel[metric]
                ax.plot(
                    panel["bin"], values, style, color=color, linewidth=1.25,
                    markersize=3.5, markerfacecolor=marker_face, label=label,
                )
        row[0].set_ylabel(row_label)
        for ax in row:
            ax.grid(axis="y", color="#dddddd", linewidth=0.5)
    for top, bottom, title in zip(axes[0], axes[-1], METRIC_TITLES.values()):
        top.set_title(title)
        bottom.set(xlabel="Bin", xticks=range(24, 31))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.savefig(path)
    plt.close(fig)


def main():
    """Print selection and score statistics and save the two comparison PDFs."""
    results = load_results()
    config, parameter_count, lowest_loss_parameter_count, lowest_mean_val_bce = (
        select_configuration(results)
    )
    model = config[0]
    config_filter = [pl.col(column) == value for column, value in zip(CONFIG_COLUMNS, config)]
    selected_training = results["training"].filter(*config_filter)
    losses = selected_training["val_bce"]
    mean_loss = losses.mean()
    print(f"Selected configuration {config}")
    print(
        f"Trainable parameters {parameter_count:,} selected vs "
        f"{lowest_loss_parameter_count:,} lowest-loss "
        f"({lowest_loss_parameter_count / parameter_count:.1f}x)"
    )
    print(
        f"Selected mean validation BCE {mean_loss:.4f}, "
        f"gap to lowest {mean_loss - lowest_mean_val_bce:.4f}, "
        f"seed range {losses.max() - losses.min():.4f}"
    )

    metrics = results["metrics"]
    recurrent = metrics.filter(*config_filter)
    scores = score_bins(recurrent, metrics.filter(pl.col("model") == "brownian"))
    forecasts = results["forecasts"]
    cycle_counts = {
        split: probabilities.shape[0]
        for split, probabilities in forecasts[("brownian",)].items()
    }
    print_comparison(scores, model, cycle_counts)

    # Average each seed's Brier scores over the bins before taking the range.
    test_brier = (
        recurrent.filter(pl.col("split") == "test")
        .group_by("seed")
        .agg(pl.col("brier").mean())["brier"]
    )
    print(f"{model.upper()} test Brier across seeds {test_brier.min():.4f}–{test_brier.max():.4f}")
    losses, cases = count_seed_bin_losses(recurrent, metrics.filter(pl.col("model") == "brownian"))
    print(f"{model.upper()} Brier at least Brownian's in {losses} of {cases} split, bin and seed cases")
    agreement = test_call_agreement(forecasts, config, selected_training["seed"])
    print(f"Test Up/Down call agreement {agreement:.1%}")
    del forecasts, results

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        plot_scores(
            model, scores, output_dir / "baseline_comparison_test.pdf",
            splits={"test": ""}, figsize=(6.5, 2.3),
        )
        plot_scores(
            model, scores, output_dir / "baseline_comparison_train_val.pdf",
            splits={"train": "Training", "val": "Validation"}, figsize=(6.5, 4.2),
        )


if __name__ == "__main__":
    main()
