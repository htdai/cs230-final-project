"""Prepare cycle data, produce probability forecasts, and evaluate models.

Each example is one five-minute market with 30 ten-second input bins and one
official outcome: Down=0 or Up=1. ``prepare_data`` reads the two project
Parquets and splits cycles chronologically into validation (20%), training
(60%), and test (20%), fitting all scaling constants on training only.

Inputs have shape ``(B, 30, 5)``. Their features, in order, are standardized
log trade count, standardized log total notional, trade imbalance, scaled
cumulative return, and fraction of the cycle remaining. Models return Up
probabilities of shape ``(B, 30)``; each output must use only its input prefix.

The project forecasts at bins 24 through 30: 240 through 300 seconds after
opening, or 60 through 0 seconds before cycle end. The pipeline retains these
seven output positions, giving forecasts of shape ``(B, 7)``, while supplying
the full input history. Neural training and validation losses use the same
seven positions. Brier score and accuracy are reported separately at each.

This module performs inference with fitted models; the zero-drift and fitted-
drift Brownian baselines need no training. Results are returned in memory
without writing files. Run ``python pipeline.py`` to print test scores.

Examples
--------
Access aligned forecasts, outcomes, and metrics from a notebook::

    from pipeline import run_pipeline

    results = run_pipeline()
    probabilities = results["forecasts"]["brownian"]["test"]
    outcomes = results["batches"]["test"]["y"]
    metrics = results["metrics"]

"""

import polars as pl
import torch

from data.preprocess import FEATURE_NAMES, SECONDS_PER_CYCLE, prepare_data
from models.brownian import BrownianBaseline

TIME_INDEX = FEATURE_NAMES.index("fraction_remaining")
# Bins 24 through 30 use zero-based indices 23 through 29.
FORECAST_BINS = slice(23, 30)


@torch.no_grad()
def evaluate_forecasts(probabilities, outcomes, fraction_remaining):
    """Calculate Brier score and accuracy at each of the seven forecast bins.

    Parameters
    ----------
    probabilities : torch.Tensor
        Float32 Up probabilities of shape ``(B, 7)`` for bins 24 through 30.
    outcomes : torch.Tensor
        Float32 official outcomes of shape ``(B,)``, with Down=0 and Up=1.
        Outcomes must be on the same device and in the same cycle order as
        ``probabilities``.
    fraction_remaining : torch.Tensor
        Remaining-time feature of shape ``(B, 7)``, selected from the same
        input batch at ``FORECAST_BINS``. All cycles use the same bin times.

    Returns
    -------
    polars.DataFrame
        Seven rows, with ``bin_index``, ``second_from_cycle_end``,
        ``brier``, and ``accuracy``. Brier score is the mean squared probability
        error; accuracy classifies probabilities at or above 0.5 as Up.
        Scores average over cycles within each bin. ``bin_index`` preserves
        the original zero-based indices 23 through 29.

    Notes
    -----
    The final bin is included: observing the complete Binance cycle does not
    reveal the official Polymarket outcome with certainty.
    """
    # Broadcast each cycle's outcome across its seven forecast probabilities.
    outcomes = outcomes[:, None]
    brier = (probabilities - outcomes).square().mean(dim=0)
    accuracy = ((probabilities >= 0.5) == outcomes).float().mean(dim=0)
    # Every cycle has the same bin times, so one row supplies the clock.
    seconds_remaining = (fraction_remaining[0] * SECONDS_PER_CYCLE).round()
    return pl.DataFrame(
        {
            "bin_index": range(FORECAST_BINS.start, FORECAST_BINS.stop),
            "second_from_cycle_end": seconds_remaining.to(torch.int16).cpu().numpy(),
            "brier": brier.cpu().numpy(),
            "accuracy": accuracy.cpu().numpy(),
        }
    )


def run_pipeline(models=None, device=None):
    """Load all splits and collect forecasts and metrics for bins 24 through 30.

    Parameters
    ----------
    models : dict of str to torch.nn.Module, optional
        Named models mapping ``X`` of shape ``(B, 30, 5)`` to Up probabilities
        of shape ``(B, 30)``, with each output using only its input prefix.
        Always includes ``"brownian"`` (zero drift) and ``"brownian_drift"``
        (fitted drift) first, in that order. Missing baselines are added;
        supplied models under these names are retained.
        Models with trainable parameters should already be fitted using
        output positions ``FORECAST_BINS`` for training and validation losses.
    device : str or torch.device, optional
        Execution device. Uses MPS when available, otherwise PyTorch's
        standard host device. Models and batch tensors are moved there.

    Returns
    -------
    dict
        ``batches`` contains ``"val"``, ``"train"``, and ``"test"`` batches,
        each with full inputs ``X``, outcomes ``y``, cycle IDs, UTC start times,
        and unscaled price indices. Tensors are on the execution device.
        ``scaling`` contains the fitted preprocessing constants.
        ``models`` contains both baselines and any other supplied models in
        evaluation mode.
        ``forecasts[model_name][split]`` contains a float32 probability tensor
        of shape ``(B, 7)``, aligned with that split's outcomes and cycle IDs.
        Its columns correspond to bins 24 through 30, in chronological order.
        ``metrics`` is a Polars DataFrame combining ``evaluate_forecasts``
        results with ``model`` and ``split`` columns.

    Notes
    -----
    Supplied models must use the same preprocessing and fitted training
    scales as these batches. Models are moved to the execution device and
    switched to evaluation mode. Inference does not track gradients.
    """
    batches, scaling = prepare_data()
    # Keep both baselines first, retaining any supplied instances by name.
    models = {
        "brownian": BrownianBaseline(),
        "brownian_drift": BrownianBaseline(estimate_drift=True),
        **(models or {}),
    }
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    for batch in batches.values():
        for key in ("X", "y", "price_index_last"):
            batch[key] = batch[key].to(device)

    forecasts = {}
    metrics = []
    for name, model in models.items():
        model.to(device).eval()
        forecasts[name] = {}
        for split, batch in batches.items():
            with torch.no_grad():
                # Keep the full history; select only the forecast outputs.
                probabilities = model(batch["X"])[:, FORECAST_BINS]
            forecasts[name][split] = probabilities
            metrics.append(
                evaluate_forecasts(
                    probabilities,
                    batch["y"],
                    batch["X"][:, FORECAST_BINS, TIME_INDEX],
                    # Put model and split identifiers first in the combined score table.
                )
                .with_columns(
                    pl.lit(name).alias("model"),
                    pl.lit(split).alias("split"),
                )
                .select("model", "split", pl.exclude("model", "split"))
            )

    return {
        "batches": batches,
        "scaling": scaling,
        "models": models,
        "forecasts": forecasts,
        "metrics": pl.concat(metrics),
    }


if __name__ == "__main__":
    results = run_pipeline()
    print("Test scores for bins 24 through 30 (zero-based indices 23 through 29):")
    print(results["metrics"].filter(pl.col("split") == "test"))
