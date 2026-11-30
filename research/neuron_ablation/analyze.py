"""Print test scores after freezing neurons of the selected RNN.

Print the selected seed, readout weights, per-bin training mean activations,
and bin-averaged scores and relative Brier changes for each ablation.
"""

import polars as pl
import torch

from pipeline import FORECAST_BINS, TIME_INDEX, evaluate_forecasts
from research.common import load_results, select_configuration, select_seed

METRICS = ("brier", "roc_auc", "accuracy")
ABLATIONS = (
    ("Full model", ()),
    ("Freeze neuron 1", (1,)),
    ("Freeze neuron 2", (2,)),
    ("Freeze neuron 3", (3,)),
    ("Freeze neuron 4", (4,)),
    ("Freeze neurons 2 and 3", (2, 3)),
    ("Freeze neurons 1 and 4", (1, 4)),
)


def print_scores(scores):
    """Print bin-averaged test scores and relative Brier changes.

    Parameters
    ----------
    scores : list of tuple
        Row label, Brier, ROC-AUC, and accuracy for each model or ablation.
        The full model comes first and Brownian comes last.
    """
    full_brier = scores[0][1]
    brownian_brier = scores[-1][1]
    print(
        f"{'Test model':<23} {'Brier':>7} {'ROC-AUC':>7} {'Accuracy':>8}"
        f" {'Brier change vs full':>20} {'Brier reduction vs Brownian':>27}"
    )
    for label, brier, auc, accuracy in scores:
        change = brier / full_brier - 1
        reduction = 1 - brier / brownian_brier
        print(
            f"{label:<23} {brier:7.4f} {auc:7.3f} {accuracy:8.1%}"
            f" {change:+20.2%} {reduction:+27.2%}"
        )


@torch.no_grad()
def main():
    """Print the selected readout, training means, and test ablation scores."""
    torch.set_num_threads(1)
    results = load_results()
    configuration, *_ = select_configuration(results)
    seed = select_seed(results["training"], configuration)
    model_key = (*configuration, seed)
    model = results["models"][model_key].eval()
    weights, bias = model.output.weight[0], model.output.bias[0]

    train_hidden, _ = model.recurrent(results["batches"]["train"]["X"])
    # Zero is not neutral near ±1, and the median can itself be ±1.
    # Training means roughly preserve mean logits and leave test data out.
    training_means = train_hidden[:, FORECAST_BINS].mean(dim=0)
    del train_hidden

    print(f"Selected seed = {seed}")
    print("Readout weights (neuron order) = " + ", ".join(f"{weight:+.6f}" for weight in weights))
    print("\nTraining mean activations by neuron and forecast bin")
    bins = range(FORECAST_BINS.start, FORECAST_BINS.stop)
    print(f"{'Neuron':<9}" + "".join(f"{bin_index + 1:>10}" for bin_index in bins))
    for neuron, means in enumerate(training_means.T, start=1):
        print(f"{neuron:<9}" + "".join(f"{mean:+10.6f}" for mean in means))

    batch = results["batches"]["test"]
    hidden, _ = model.recurrent(batch["X"])
    hidden = hidden[:, FORECAST_BINS]
    fraction_remaining = batch["X"][:, FORECAST_BINS, TIME_INDEX]
    scores = []
    for label, frozen in ABLATIONS:
        activations = hidden
        if frozen:
            indices = [neuron - 1 for neuron in frozen]
            activations = hidden.clone()
            activations[..., indices] = training_means[:, indices]
        probabilities = (activations @ weights + bias).sigmoid()
        if not frozen:
            # CPU and saved CUDA probabilities differ by up to about 3e-5.
            torch.testing.assert_close(
                probabilities, results["forecasts"][model_key]["test"], rtol=0, atol=5e-5,
            )
        metrics = evaluate_forecasts(probabilities, batch["y"], fraction_remaining)
        scores.append((label, *metrics.select(*METRICS).mean().row(0)))

    brownian = results["metrics"].filter(
        pl.col("model") == "brownian", pl.col("split") == "test",
        pl.col("bin_index").is_in(bins),
    )
    scores.append(("Brownian baseline", *brownian.select(*METRICS).mean().row(0)))
    print()
    print_scores(scores)


if __name__ == "__main__":
    main()
