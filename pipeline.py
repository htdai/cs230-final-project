"""Train and evaluate probability forecasts for five-minute Bitcoin cycles.

Models map float32 inputs ``(B, 30, 5)`` to Up probabilities ``(B, 30)``.
Each output must use only its input prefix.
Training and evaluation use bins 24 through 30: 60 through 0 seconds before
cycle end. The Brownian baseline and every trained neural configuration
are evaluated on training, validation, and test cycles.
"""

from copy import deepcopy
from itertools import count, product
from pathlib import Path

import polars as pl
import torch
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score

from data.preprocess import FEATURE_NAMES, SECONDS_PER_CYCLE, prepare_data
from models.brownian import BrownianBaseline
from models.gru import GRUModel
from models.lstm import LSTMModel
from models.rnn import RNNModel

TIME_INDEX = FEATURE_NAMES.index("fraction_remaining")
NAS_PROJECT_DIR = Path("/soalnas/share/data/htdai/cs230_final_project")
RESEARCH_DIR = (
    NAS_PROJECT_DIR / "research"
    if NAS_PROJECT_DIR.is_dir()
    else Path(__file__).resolve().parent / "research"
)
# Bins 24 through 30 use zero-based indices 23 through 29.
FORECAST_BINS = slice(23, 30)
# Tuple-key order, also used for configuration columns in the result tables.
MODEL_COLUMNS = (
    "model",
    "hidden_size",
    "num_layers",
    "inter_layer_dropout",
    "output_dropout",
    "learning_rate",
    "patience",
    "seed",
)


@torch.no_grad()
def evaluate_forecasts(probabilities, outcomes, fraction_remaining):
    """Calculate forecast scores and confusion counts at each forecast bin.

    Parameters
    ----------
    probabilities : torch.Tensor
        Float32 Up probabilities of shape ``(B, 7)`` for bins 24 through 30.
    outcomes : torch.Tensor
        Float32 official outcomes of shape ``(B,)``, with Down=0 and Up=1.
        Must match the device and cycle order of ``probabilities``.
    fraction_remaining : torch.Tensor
        Float32 remaining-time feature of shape ``(B, 7)``, aligned with
        ``probabilities``. All cycles use the same bin times.

    Returns
    -------
    polars.DataFrame
        Seven rows with ``bin_index`` (23 through 29),
        ``second_from_cycle_end``, ``brier``, ``roc_auc``, ``accuracy``,
        and confusion counts ``tp``, ``tn``, ``fp``, ``fn``.
        Up is positive; classification uses a threshold of 0.5, inclusive.
    """
    # Compute ROC-AUC from probabilities, before applying the threshold.
    outcomes_numpy = outcomes.cpu().numpy()
    roc_auc = [roc_auc_score(outcomes_numpy, p) for p in probabilities.cpu().numpy().T]
    # Broadcast each cycle's outcome across its seven forecast probabilities.
    outcomes = outcomes[:, None]
    brier = (probabilities - outcomes).square().mean(dim=0)
    predicted_up = probabilities >= 0.5
    actual_up = outcomes.bool()
    tp = (predicted_up & actual_up).sum(dim=0)
    tn = (~predicted_up & ~actual_up).sum(dim=0)
    fp = (predicted_up & ~actual_up).sum(dim=0)
    fn = (~predicted_up & actual_up).sum(dim=0)
    accuracy = (tp + tn) / len(outcomes)
    # Every cycle has the same bin times, so one row supplies the clock.
    seconds_remaining = (fraction_remaining[0] * SECONDS_PER_CYCLE).round()
    return pl.DataFrame(
        {
            "bin_index": range(FORECAST_BINS.start, FORECAST_BINS.stop),
            "second_from_cycle_end": seconds_remaining.to(torch.int16).cpu().numpy(),
            "brier": brier.cpu().numpy(),
            "roc_auc": pl.Series(roc_auc, dtype=pl.Float32),
            "accuracy": accuracy.cpu().numpy(),
            "tp": tp.cpu().numpy(),
            "tn": tn.cpu().numpy(),
            "fp": fp.cpu().numpy(),
            "fn": fn.cpu().numpy(),
        }
    )


def train_model(model, train_batch, val_batch, learning_rate=0.001, patience=100):
    """Fit one recurrent model and restore its best validation checkpoint.

    Parameters
    ----------
    model : torch.nn.Module
        Initialized recurrent model with a ``logits`` method, on the same
        device as both batches.
    train_batch, val_batch : dict
        Preprocessed batches with float32 inputs ``X`` of shape ``(B, 30, 5)``
        in ``FEATURE_NAMES`` order and float32 official outcomes ``y`` of
        shape ``(B,)``, with Down=0 and Up=1. Batch sizes may differ.
    learning_rate : float, default=0.001
        Adam learning rate.
    patience : int, default=100
        Consecutive updates allowed without a new minimum validation BCE.

    Returns
    -------
    dict
        ``best_epoch`` (zero-based), ``epochs`` (total updates), and
        ``val_bce`` (best validation binary cross-entropy).

    Notes
    -----
    Each epoch is one full-batch Adam update. Training and validation use
    mean BCE over bins 24 through 30; validation disables dropout. There is
    no epoch cap. The model is updated in place and left in evaluation mode
    with its best validation weights restored.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_function = torch.nn.BCEWithLogitsLoss()
    # Repeat each cycle's outcome across the seven supervised forecast bins.
    train_outcomes = train_batch["y"][:, None].expand(-1, 7)  # Shape (B, 7)
    val_outcomes = val_batch["y"][:, None].expand(-1, 7)  # Shape (B, 7)
    best_loss = float("inf")
    for epoch in count(0):
        model.train()
        optimizer.zero_grad()
        train_logits = model.logits(train_batch["X"])[:, FORECAST_BINS]  # Shape (B, 7)
        train_loss = loss_function(train_logits, train_outcomes)
        train_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model.logits(val_batch["X"])[:, FORECAST_BINS]  # Shape (B, 7)
            val_loss = loss_function(val_logits, val_outcomes).item()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = deepcopy(model.state_dict())
        if epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "epochs": epoch + 1, "val_bce": best_loss}


def _train_configuration(model_class, model_key, train_batch, val_batch, device):
    """Initialize and train one configuration in its worker process.

    Parameters
    ----------
    model_class : type
        RNN, GRU, or LSTM model class.
    model_key : tuple
        Configuration tuple in ``MODEL_COLUMNS`` order.
    train_batch, val_batch : dict
        Preprocessed batches with float32 inputs ``X`` of shape ``(B, 30, 5)``
        in ``FEATURE_NAMES`` order and float32 official outcomes ``y`` of
        shape ``(B,)``, with Down=0 and Up=1. Batch sizes may differ.
        Input tensors must be on CPU.
    device : str
        Training device.

    Returns
    -------
    model_key : tuple
        Configuration tuple in ``MODEL_COLUMNS`` order.
    model : torch.nn.Module
        Fitted recurrent model in evaluation mode, on CPU.
    summary : dict
        ``best_epoch`` (zero-based), ``epochs`` (total updates), and
        ``val_bce`` (best validation binary cross-entropy).
    """
    _, hidden, layers, inter, output, learning_rate, patience, seed = model_key
    # Each process has its own random state for initialization and dropout.
    torch.manual_seed(seed)
    model = model_class(
        hidden_size=hidden,
        num_layers=layers,
        inter_layer_dropout=inter,
        output_dropout=output,
    ).to(device)
    train_batch = {key: train_batch[key].to(device) for key in ("X", "y")}
    val_batch = {key: val_batch[key].to(device) for key in ("X", "y")}
    summary = train_model(model, train_batch, val_batch, learning_rate, patience)
    # Transfer CPU models between processes; accelerator tensors stay in their worker.
    model = model.cpu()
    # Release training buffers before the worker starts its next configuration.
    del train_batch, val_batch
    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()
    return model_key, model, summary


def run_pipeline(*, train=True, seeds=(0,), patience=100, n_jobs=4):
    """Train models, evaluate every split, and cache the results.

    Parameters
    ----------
    train : bool, default=True
        Fit every RNN, GRU, and LSTM configuration in the grid below.
        If False, run only the Brownian baseline.
    seeds : sequence of int, default=(0,)
        Initialization and dropout seeds. Fit the neural grid for each seed.
    patience : int, default=100
        Consecutive updates allowed without a new minimum validation BCE.
    n_jobs : int, default=4
        Independent training processes; 1 runs sequentially.

    Returns
    -------
    dict
        ``batches`` contains preprocessed validation, training, and test
        batches from ``prepare_data``, with tensors on the execution device.
        ``scaling``: Training-only scaling constants returned by ``fit_scaling``.
        ``models`` holds models in evaluation mode, keyed by
        ``("brownian",)`` or neural
        configuration tuples in ``MODEL_COLUMNS`` order.
        ``forecasts[model_key][split]``: Float32 Up probabilities of shape
        ``(B, 7)`` for bins 24 through 30.
        Rows match the split's outcomes and cycle IDs.
        ``metrics`` is a Polars DataFrame of forecast scores and confusion
        counts from ``evaluate_forecasts``, with split and configuration
        columns. Neural settings are null for the baseline.
        ``training`` is a Polars DataFrame of neural configurations and
        ``train_model`` summaries, empty when ``train=False``.

    Notes
    -----
    Workers share the first visible CUDA GPU when available; otherwise,
    they use MPS or CPU.
    Results go to the NAS project's ``research`` folder on SOAL and the
    repository's ``research`` folder locally. Each run overwrites
    ``RESEARCH_DIR / "results.pt"`` with the returned dictionary; reload
    with ``torch.load(..., map_location="cpu", weights_only=False)``.
    """
    batches, scaling = prepare_data()
    models = {("brownian",): BrownianBaseline()}
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    training = []
    if train:
        jobs = []
        for seed in seeds:
            for name, model_class in (
                ("rnn", RNNModel),
                ("gru", GRUModel),
                ("lstm", LSTMModel),
            ):
                for hidden, layers, inter, output, learning_rate in product(
                    (1, 2, 4, 8, 16),
                    (1, 2, 4),
                    (0.0, 0.25, 0.5),
                    (0.0, 0.25, 0.5),
                    (1e-5, 5e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 5e-2, 0.1, 0.5),
                ):
                    # Inter-layer dropout has no effect on a single recurrent layer.
                    if layers == 1 and inter != 0.0:
                        continue
                    model_key = (
                        name,
                        hidden,
                        layers,
                        inter,
                        output,
                        learning_rate,
                        patience,
                        seed,
                    )
                    jobs.append(
                        delayed(_train_configuration)(
                            model_class,
                            model_key,
                            batches["train"],
                            batches["val"],
                            device,
                        )
                    )

        # Processes isolate seeds; ordered results preserve the grid order.
        fitted = Parallel(n_jobs=n_jobs, backend="loky", return_as="generator")(jobs)
        for model_key, model, summary in fitted:
            training.append({**dict(zip(MODEL_COLUMNS, model_key)), **summary})
            models[model_key] = model
            print(
                f"{model_key}: val_bce={summary['val_bce']:.6f}, "
                f"best_epoch={summary['best_epoch']}, epochs={summary['epochs']}",
                flush=True,
            )

    for batch in batches.values():
        for key in ("X", "y", "price_index_last"):
            batch[key] = batch[key].to(device)

    forecasts = {}
    metrics = []
    for model_key, model in models.items():
        model.to(device).eval()
        forecasts[model_key] = {}
        for split, batch in batches.items():
            with torch.no_grad():
                # Keep the full history; select only the forecast outputs.
                probabilities = model(batch["X"])[:, FORECAST_BINS]
            forecasts[model_key][split] = probabilities
            metrics.append(
                evaluate_forecasts(
                    probabilities,
                    batch["y"],
                    batch["X"][:, FORECAST_BINS, TIME_INDEX],
                )
                .with_columns(
                    pl.lit(split).alias("split"),
                    *(
                        pl.lit(value).alias(column)
                        for column, value in zip(MODEL_COLUMNS, model_key)
                    ),
                )
                .select("model", "split", pl.exclude("model", "split"))
            )

    results = {
        "batches": batches,
        "scaling": scaling,
        "models": models,
        "forecasts": forecasts,
        # Brownian rows have nulls for the neural configuration columns.
        "metrics": pl.concat(metrics, how="diagonal"),
        "training": pl.DataFrame(training),
    }
    RESEARCH_DIR.mkdir(exist_ok=True)
    torch.save(results, RESEARCH_DIR / "results.pt")
    return results


if __name__ == "__main__":
    results = run_pipeline(seeds=tuple(range(10)))
    print("Test scores for bins 24 through 30 (zero-based indices 23 through 29):")
    print(results["metrics"].filter(pl.col("split") == "test"))
