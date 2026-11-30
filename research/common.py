"""Load saved forecasts and share plot styling and model selection."""

import polars as pl
import torch

from pipeline import MODEL_COLUMNS, RESEARCH_DIR

CONFIG_COLUMNS = MODEL_COLUMNS[:-1]
PLOT_STYLE = {
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
}
LOSS_TOLERANCE = 0.001


def load_results():
    """Memory-map the saved pipeline results on CPU.

    Returns
    -------
    dict
        Pipeline results from ``RESEARCH_DIR / "results.pt"``, including
        training summaries, models, forecasts, metrics, and input batches.
    """
    return torch.load(
        RESEARCH_DIR / "results.pt", map_location="cpu", weights_only=False, mmap=True
    )


def select_configuration(results):
    """Choose the smallest recurrent configuration within the loss tolerance.

    Parameters
    ----------
    results : dict
        Saved pipeline results. The ``training`` table supplies validation
        BCE for each configuration and seed. The ``models`` dictionary
        supplies the seed-0 checkpoints used to count trainable parameters.

    Returns
    -------
    configuration : tuple
        Selected configuration in ``CONFIG_COLUMNS`` order, without seed.
    parameter_count : int
        Trainable parameter count of the selected configuration.
    lowest_loss_parameter_count : int
        Trainable parameter count of the configuration with the lowest
        mean validation BCE.
    lowest_mean_val_bce : float
        Lowest mean validation BCE across configurations.

    Notes
    -----
    A configuration qualifies when its mean validation BCE across seeds is
    at most ``LOSS_TOLERANCE`` above the minimum. Lower mean loss breaks
    parameter-count ties, followed by configuration order.
    """
    by_loss = (
        results["training"]
        .group_by(*CONFIG_COLUMNS)
        .agg(pl.col("val_bce").mean())
        .sort("val_bce", *CONFIG_COLUMNS)
    )
    lowest_mean_val_bce = by_loss["val_bce"][0]
    candidates = by_loss.filter(pl.col("val_bce") <= lowest_mean_val_bce + LOSS_TOLERANCE)
    models = results["models"]
    parameter_counts = [
        sum(p.numel() for p in models[(*configuration, 0)].parameters() if p.requires_grad)
        for configuration in candidates.select(*CONFIG_COLUMNS).iter_rows()
    ]
    # The first minimum count also has the lowest loss among tied candidates.
    selected = min(range(len(parameter_counts)), key=parameter_counts.__getitem__)
    return (
        candidates.select(*CONFIG_COLUMNS).row(selected),
        parameter_counts[selected],
        parameter_counts[0],
        lowest_mean_val_bce,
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
