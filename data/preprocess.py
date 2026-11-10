"""Prepare full PyTorch batches from the project's two Parquet files.

One example is one five-minute cycle. Chronologically, the earliest 20% of
cycles with official outcomes form validation, the next 60% training,
and the last 20% test.
All fitted scaling statistics come from the training split only.

Inputs have shape ``(B, 30, 5)``: cycles, completed ten-second bins, and
features in ``FEATURE_NAMES`` order. Official outcomes have shape ``(B,)``,
with Down=0 and Up=1. Each cycle has the same outcome at every forecast time.
All tensors use float32. Unscaled price indices are retained as metadata.

Examples
--------
Load everything needed for training and evaluation:

    from data.preprocess import prepare_data

    batches, scaling = prepare_data()
    X_train = batches["train"]["X"]
    y_train = batches["train"]["y"]
    X_val = batches["val"]["X"]
    y_val = batches["val"]["y"]
    X_test = batches["test"]["X"]
    y_test = batches["test"]["y"]

For a model with one output per bin, broadcast the cycle outcomes with
``y_train[:, None].expand(-1, X_train.shape[1])``. Use a forward-only sequence
model or causal mask so an early forecast cannot see later bins. Bin 0
completes at 10 seconds; bin 29 completes at 300 seconds and is an endpoint
observation, not an advance forecast.
"""

from pathlib import Path

import numpy as np
import polars as pl
import torch

DATA_DIR = Path(__file__).resolve().parent
BINS_PER_CYCLE = 30
SECONDS_PER_CYCLE = 300
RAW_COLUMNS = (
    "trade_count",
    "total_usdt_notional",
    "signed_usdt_notional",
    "price_index_last",
    "second_from_cycle_end",
)
FEATURE_NAMES = (
    "standardized_log_trade_count",
    "standardized_log_total_usdt_notional",
    "trade_imbalance",
    "scaled_cumulative_return",
    "fraction_remaining",
)


def load_cycles():
    """Read and align cycles with official outcomes and their Binance observations.

    Returns
    -------
    cycles : polars.DataFrame
        Cycle IDs, UTC start timestamps, and official outcomes in chronological order.
        Cycles without an official outcome are excluded before splitting.
    raw : numpy.ndarray
        Float32 observations of shape ``(B, 30, 5)`` in ``RAW_COLUMNS`` order.
        The first axis matches ``cycles``; the second follows ``bin_index``.

    Notes
    -----
    File paths are relative to this module, so terminal and notebook callers
    need not change working directory. Alignment uses cycle and bin IDs,
    rather than relying on the Parquets' physical row order.
    """
    cycles = (
        pl.read_parquet(DATA_DIR / "cycles.parquet")
        .drop_nulls("settled_outcome")
        .sort("cycle_start_utc")
    )
    bins = pl.read_parquet(
        DATA_DIR / "binance_cycle_bins.parquet",
        columns=["cycle_id", "bin_index", *RAW_COLUMNS],
    )

    # Keep labeled cycles and explicitly order their bins before reshaping.
    bins = bins.join(
        cycles.select("cycle_id", "cycle_start_utc"),
        on="cycle_id",
        how="inner",
    ).sort(["cycle_start_utc", "bin_index"])
    raw = (
        bins.select(RAW_COLUMNS)
        .cast(pl.Float32)
        .to_numpy()
        .reshape(len(cycles), BINS_PER_CYCLE, len(RAW_COLUMNS), order="C")
    )
    return cycles, raw


def fit_scaling(raw_train):
    """Estimate input scaling constants from training cycles only.

    Parameters
    ----------
    raw_train : numpy.ndarray
        Float32 observations of shape ``(B, 30, 5)`` in ``RAW_COLUMNS`` order.
        Training cycles only.

    Returns
    -------
    dict
        ``activity_mean`` and ``activity_std`` are length-two arrays for
        log1p trade count and log1p unsigned notional. ``return_rms`` is the
        root mean square of cumulative returns relative to cycle opening.

    Notes
    -----
    Statistics pool all training cycles and bins. Standard deviations use
    ``ddof=1``. Returns are scaled without centering, preserving zero as the
    opening-price threshold. Imbalance and remaining time have natural
    bounded scales and require no fitted constants.
    """
    activity = np.log1p(raw_train[:, :, :2])
    cumulative_return = raw_train[:, :, 3] - 1
    return {
        "activity_mean": activity.mean(axis=(0, 1)),
        "activity_std": activity.std(axis=(0, 1), ddof=1),
        "return_rms": np.sqrt(np.mean(cumulative_return**2)),
    }


def transform_inputs(raw, scaling):
    """Apply financial feature transformations and fitted training scales.

    Parameters
    ----------
    raw : numpy.ndarray
        Float32 observations of shape ``(B, 30, 5)`` in ``RAW_COLUMNS`` order.
    scaling : dict
        Training-only scaling constants returned by ``fit_scaling``.

    Returns
    -------
    torch.Tensor
        Float32 inputs of shape ``(B, 30, 5)`` in ``FEATURE_NAMES`` order.
        The tensor is contiguous.

    Notes
    -----
    Log1p compresses the large range of nonnegative trade counts and dollar
    volumes while retaining zero activity. Signed notional divided by total
    notional measures aggressor trade imbalance in [-1, 1]; a bin with no
    trades receives zero imbalance. This is not order-book imbalance.

    The price feature remains a cumulative return, not its first difference.
    Remaining seconds are measured at each bin's end and divided by 300,
    giving 290/300 for the first bin and zero for the last. There is no
    per-cycle normalization or use of later bins to transform earlier ones.
    """
    activity = np.log1p(raw[:, :, :2])
    activity = (activity - scaling["activity_mean"]) / scaling["activity_std"]

    # Separate the direction of trade flow from its overall dollar magnitude.
    total_notional = raw[:, :, 1]
    signed_notional = raw[:, :, 2]
    imbalance = np.divide(
        signed_notional,
        total_notional,
        out=np.zeros_like(signed_notional),
        where=total_notional > 0,
    )

    # Preserve zero as the cycle-opening price threshold.
    cumulative_return = (raw[:, :, 3] - 1) / scaling["return_rms"]
    remaining = raw[:, :, 4] / SECONDS_PER_CYCLE
    features = np.stack(
        [
            activity[:, :, 0],
            activity[:, :, 1],
            imbalance,
            cumulative_return,
            remaining,
        ],
        axis=-1,
    )
    return torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))


def prepare_data():
    """Assemble chronological validation, training, and test batches.

    Returns
    -------
    batches : dict
        Keys ``"val"``, ``"train"``, and ``"test"`` each contain:

        - ``X``: Float32 inputs of shape ``(B, 30, 5)`` in ``FEATURE_NAMES`` order.
        - ``y``: Float32 official outcomes of shape ``(B,)``, with Down=0 and Up=1.
        - ``cycle_id``: length-B array of cycle identifiers.
        - ``cycle_start_utc``: length-B Polars datetime Series in UTC.
        - ``price_index_last``: unscaled float32 price indices of shape ``(B, 30)``.

        Every entry uses the same cycle order. Model Up probabilities of shape
        ``(B, 30)`` therefore align directly with these outcomes and metadata.
    scaling : dict
        Training-only scaling constants returned by ``fit_scaling``.

    Notes
    -----
    Validation comes first chronologically (20%), training follows (60%),
    and test comes last (20%). Validation and training counts round down;
    test receives the remainder. Splits contain entire cycles and one full
    batch each. The function returns everything in memory without writing
    additional datasets or modifying the source Parquets.
    """
    cycles, raw = load_cycles()
    n_val = int(0.2 * len(cycles))
    n_train = int(0.6 * len(cycles))
    splits = {
        "val": slice(0, n_val),
        "train": slice(n_val, n_val + n_train),
        "test": slice(n_val + n_train, None),
    }

    # Fit on the middle training block; reuse its constants for val and test.
    scaling = fit_scaling(raw[splits["train"]])
    batches = {}
    for name, selection in splits.items():
        rows = cycles[selection]
        observations = raw[selection]
        outcomes = (rows["settled_outcome"] == "Up").cast(pl.Float32)
        batches[name] = {
            "X": transform_inputs(observations, scaling),
            # Avoid PyTorch's warning about Polars' read-only NumPy views.
            "y": torch.from_numpy(outcomes.to_numpy(writable=True)),
            "cycle_id": rows["cycle_id"].to_numpy(),
            "cycle_start_utc": rows["cycle_start_utc"],
            "price_index_last": torch.from_numpy(observations[:, :, 3]),
        }
    return batches, scaling


if __name__ == "__main__":
    batches, scaling = prepare_data()
    for name, batch in batches.items():
        print(f"{name}: X={tuple(batch['X'].shape)}, y={tuple(batch['y'].shape)}")
