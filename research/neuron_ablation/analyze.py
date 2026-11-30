"""Print test scores for frozen neurons and re-fitted readouts of the selected RNN.

Print the selected seed, readout weights, per-bin training mean activations,
and bin-averaged test scores and relative Brier changes for each ablation.
Re-fit each readout on the training activations of the neurons kept.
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
    ("Neuron 1 only", (2, 3, 4)),
    ("Neuron 4 only", (1, 2, 3)),
)


@torch.enable_grad()
def fit_readout(activations, outcomes):
    """Fit a logistic readout by minimizing mean training BCE.

    Parameters
    ----------
    activations : torch.Tensor
        Training activations of shape ``(cycles, 7, kept_neurons)`` for bins
        24 through 30.
    outcomes : torch.Tensor
        Binary outcomes of shape ``(cycles,)``, shared across each cycle's bins.

    Returns
    -------
    weights : torch.Tensor
        Float64 readout weight for each kept neuron.
    bias : torch.Tensor
        Scalar float64 readout bias.
    """
    activations = activations.double()
    targets = outcomes.double()[:, None].expand(activations.shape[:2])
    coefficients = activations.new_zeros(activations.shape[-1] + 1, requires_grad=True)
    # This convex problem has at most five parameters and about 68k observations,
    # so optimize to convergence without early stopping.
    optimizer = torch.optim.LBFGS(
        [coefficients], max_iter=200, tolerance_grad=1e-9, tolerance_change=1e-14,
        line_search_fn="strong_wolfe",
    )

    def closure():
        """Recompute mean training BCE and its gradient.

        Returns
        -------
        torch.Tensor
            Mean BCE over all training cycles and forecast bins.
        """
        optimizer.zero_grad()
        logits = activations @ coefficients[:-1] + coefficients[-1]
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    closure()
    gradient_norm = coefficients.grad.norm().item()
    if not gradient_norm <= 1e-7:
        raise RuntimeError(f"Readout fit did not converge (gradient norm {gradient_norm:.2e})")
    fitted = coefficients.detach()
    return fitted[:-1], fitted[-1]


def print_scores(scores):
    """Print bin-averaged test scores and relative Brier changes.

    Parameters
    ----------
    scores : list of tuple
        Row label and two triples of Brier, ROC-AUC, and accuracy, for the
        frozen and re-fitted variants in that order. The full model comes
        first and Brownian comes last, with the same scores in both variants.
    """
    full_brier = scores[0][1][0]
    brownian_brier = scores[-1][1][0]
    print(
        f"{'':23} {'Test Brier':^17} {'Test ROC-AUC':^17} {'Test accuracy':^17}"
        f" {'Frozen Brier':>14} {'Brier reduction vs Brownian':^28}"
    )
    variants = f"{'Frozen':>7} {'Re-fitted':>9}"
    print(
        f"{'Test model':<23} {variants} {variants} {variants}"
        f" {'change vs full':>14} {'Frozen':>14} {'Re-fitted':>13}"
    )
    for label, (brier, auc, accuracy), (refit_brier, refit_auc, refit_accuracy) in scores:
        change = brier / full_brier - 1
        reduction = 1 - brier / brownian_brier
        refit_reduction = 1 - refit_brier / brownian_brier
        print(
            f"{label:<23} {brier:7.4f} {refit_brier:9.4f} {auc:7.3f} {refit_auc:9.3f}"
            f" {accuracy:7.1%} {refit_accuracy:9.1%} {change:+14.2%}"
            f" {reduction:+14.2%} {refit_reduction:+13.2%}"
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

    train_batch = results["batches"]["train"]
    train_hidden, _ = model.recurrent(train_batch["X"])
    train_hidden = train_hidden[:, FORECAST_BINS]
    # Zero is not neutral near ±1, and the median can itself be ±1.
    # Training means roughly preserve mean logits and leave test data out.
    training_means = train_hidden.mean(dim=0)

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
        kept = [index for index in range(len(weights)) if index + 1 not in frozen]
        refit_weights, refit_bias = fit_readout(train_hidden[..., kept], train_batch["y"])
        refit_probabilities = (hidden[..., kept].double() @ refit_weights + refit_bias).sigmoid()
        refit_metrics = evaluate_forecasts(refit_probabilities, batch["y"], fraction_remaining)
        scores.append((
            label, metrics.select(*METRICS).mean().row(0),
            refit_metrics.select(*METRICS).mean().row(0),
        ))

    brownian = results["metrics"].filter(
        pl.col("model") == "brownian", pl.col("split") == "test",
        pl.col("bin_index").is_in(bins),
    )
    brownian_scores = brownian.select(*METRICS).mean().row(0)
    scores.append(("Brownian baseline", brownian_scores, brownian_scores))
    print()
    print_scores(scores)


if __name__ == "__main__":
    main()
