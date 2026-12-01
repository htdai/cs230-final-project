"""Save the four-panel bin-29 comparison to ``figures/response_curve.pdf``.

Plot observed Up shares and mean forecasts in 40 equal-count return bins
across all cycles. Print the fitted parameters for forecast bins 24–29,
and the test Brier scores and ranked Brownian-relative reductions for each
of those bins and their mean.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import norm, t

from data.preprocess import BINS_PER_CYCLE
from models.brownian import RETURN_INDEX
from pipeline import FORECAST_BINS
from research.common import PLOT_STYLE, load_results, select_configuration, select_seed

FORECAST_BIN = 29
RETURN_BINS = 40
BASELINE_NAMES = ("Brownian", "Stretched normal", "Student-t", "Stretched Student-t")


def brownian_score(X, bin_index):
    """Compute the standardized Brownian forecast score for one bin.

    Parameters
    ----------
    X : torch.Tensor
        CPU inputs of shape ``(cycles, bins, features)`` in feature order.
    bin_index : int
        Zero-based index of the forecast bin, after the first bin.

    Returns
    -------
    numpy.ndarray
        Standardized projected final return for each cycle.
    """
    n = bin_index + 1
    m = BINS_PER_CYCLE - n
    cumulative = X[:, :n, RETURN_INDEX]
    current = cumulative[:, -1]
    increments = torch.diff(cumulative, dim=1, prepend=torch.zeros_like(cumulative[:, :1]))
    # Match the Brownian baseline's sample variance, including the move from the open.
    sum_squares = increments.square().cumsum(dim=1)[:, -1]
    variance = (sum_squares - current.square() / n).clamp_min(0) / (n - 1)
    mean = current * (BINS_PER_CYCLE / n)
    std = (variance * m).sqrt().clamp_min(torch.finfo(X.dtype).tiny)
    return (mean / std).numpy()


def fit_alternatives(z, outcomes):
    """Fit the three alternative CDFs by training binary cross-entropy.

    Parameters
    ----------
    z : numpy.ndarray
        Brownian scores at one forecast bin for the training cycles.
    outcomes : numpy.ndarray
        Binary Up outcomes for the same cycles.

    Returns
    -------
    tuple of float
        Scale of the stretched normal, degrees of freedom of the Student-t,
        and degrees of freedom and scale of the stretched Student-t.

    Raises
    ------
    RuntimeError
        If an alternative CDF fit fails to converge.
    """
    def loss(log_parameters, distribution, names):
        """Evaluate the training loss with positive CDF parameters.

        Parameters
        ----------
        log_parameters : numpy.ndarray
            Unconstrained log parameters, in ``names`` order.
        distribution : scipy.stats.rv_continuous
            Distribution whose CDF maps Brownian scores to Up probabilities.
        names : tuple of str
            CDF keyword argument names for the parameters being fitted.

        Returns
        -------
        float
            Mean binary cross-entropy on the training cycles.
        """
        parameters = dict(zip(names, np.exp(log_parameters)))
        p = np.clip(distribution.cdf(z, **parameters), 1e-12, 1 - 1e-12)
        return -(outcomes * np.log(p) + (1 - outcomes) * np.log1p(-p)).mean()

    parameters = []
    for distribution, names, initial in (
        (norm, ("scale",), (0.5,)),
        (t, ("df",), (0.5,)),
        (t, ("df", "scale"), (0.5, 0)),
    ):
        fit = minimize(loss, initial, args=(distribution, names), method="Nelder-Mead")
        if not fit.success:
            raise RuntimeError(f"{distribution.name} fit for {names} failed: {fit.message}")
        parameters.extend(np.exp(fit.x))
    return tuple(parameters)


def alternative_forecasts(z, parameters):
    """Apply the three fitted distributions to Brownian scores.

    Parameters
    ----------
    z : numpy.ndarray
        Brownian scores of shape ``(cycles,)`` or ``(cycles, bins)``.
    parameters : sequence of float or numpy.ndarray
        Parameters in ``fit_alternatives`` order, each scalar or one per bin.

    Returns
    -------
    tuple of numpy.ndarray
        Stretched normal, Student-t, and stretched Student-t Up forecasts,
        each with the same shape as ``z``.
    """
    c, nu, stretched_nu, stretched_c = parameters
    return norm.cdf(z, scale=c), t.cdf(z, df=nu), t.cdf(z, df=stretched_nu, scale=stretched_c)


def print_brier_scores(bins, brier):
    """Print test Brier scores and ranked reductions from Brownian.

    Parameters
    ----------
    bins : range
        One-based forecast bin numbers in row order.
    brier : numpy.ndarray
        Test scores by forecast bin and model, with columns in
        ``BASELINE_NAMES`` order followed by the RNN.
    """
    labels = (*bins, "Mean")
    brier = np.vstack((brier, brier.mean(axis=0)))
    names = (*BASELINE_NAMES, "RNN")
    widths = [max(len(name), 6) for name in names]
    print("\nTest Brier scores")
    print(f"{'Bin':>4}" + "".join(f"  {name:>{width}}" for name, width in zip(names, widths)))
    for label, row in zip(labels, brier):
        print(f"{label:>4}" + "".join(f"  {value:{width}.4f}" for value, width in zip(row, widths)))

    widths = [max(len(name), 9) for name in names]
    model_names = names[1:]
    print("\nTest Brier reductions (Brownian − model)")
    header = f"{'Bin':>4}" + "".join(f"  {name:>{width}}" for name, width in zip(names, widths))
    print(f"{header}  {'Best':<19}  Second best")

    for label, row in zip(labels, brier):
        baseline = row[0]
        reductions = baseline - row[1:]
        # Rank models by the unrounded reductions.
        best, second = sorted(range(len(reductions)), key=lambda i: -reductions[i])[:2]
        values = "".join(
            f"  {value:{width}.6f}" for value, width in zip((baseline, *reductions), widths)
        )
        print(f"{label:>4}{values}  {model_names[best]:<19}  {model_names[second]}")


def plot_response(returns, rnn, baselines, outcomes, path):
    """Save observed Up shares and mean forecasts by equal-count return bin.

    Parameters
    ----------
    returns : numpy.ndarray
        Cumulative return at the forecast bin in basis points for each cycle.
    rnn : numpy.ndarray
        RNN Up probabilities aligned with the returns.
    baselines : sequence of numpy.ndarray
        Baseline Up probabilities in ``BASELINE_NAMES`` order, aligned with
        the returns.
    outcomes : numpy.ndarray
        Binary Up outcomes aligned with the returns.
    path : pathlib.Path
        Output PDF path.
    """
    return_groups = [
        indices for indices in np.array_split(np.argsort(returns, kind="stable"), RETURN_BINS)
        if indices.size
    ]
    group_returns, observed, recurrent, *group_baselines = (
        np.array([values[indices].mean() for indices in return_groups])
        for values in (returns, outcomes, rnn, *baselines)
    )
    fig, axes = plt.subplots(1, 4, figsize=(6.5, 2.0), sharey=True, layout="constrained")
    for ax, name, baseline in zip(axes, BASELINE_NAMES, group_baselines):
        ax.axvline(0, color="#bbbbbb", linewidth=0.5)
        ax.plot(
            group_returns, observed, "o", color="black", markersize=3,
            markeredgewidth=0.65, markerfacecolor="none", label="Observed Up share", zorder=3,
        )
        ax.plot(group_returns, recurrent, color="#0072B2", linewidth=1.25, label="RNN")
        ax.plot(group_returns, baseline, "--", color="#777777", linewidth=1.25, label="Baseline")
        ax.grid(axis="y", color="#dddddd", linewidth=0.5)
        ax.set(
            title=name.replace("-t", "-$t$"), xlabel="Cumulative return (bp)",
            xlim=(-12, 12), xticks=[-10, -5, 0, 5, 10],
        )
    axes[0].set(ylabel="Probability of Up", ylim=(0, 1))
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False,
    )
    fig.savefig(path)
    plt.close(fig)


def main():
    """Print fitted parameters and test Brier tables and save the response figure."""
    torch.set_num_threads(1)
    results = load_results()
    configuration, *_ = select_configuration(results)
    seed = select_seed(results["training"], configuration)
    key = (*configuration, seed)
    rnn, brownian = results["forecasts"][key], results["forecasts"][("brownian",)]
    batches, scale = results["batches"], results["scaling"]["return_rms"] * 1e4
    del results

    bins = range(FORECAST_BINS.start + 1, FORECAST_BIN + 1)
    train = batches["train"]
    train_scores = [brownian_score(train["X"], b - 1) for b in bins]
    train_outcomes = train["y"].numpy()
    parameters = np.array([fit_alternatives(z, train_outcomes) for z in train_scores])
    print("Training fits by forecast bin")
    print(f"{'Bin':>3}  {'Stretched normal c':>18}  {'Student-t ν':>11}  {'Stretched Student-t (ν, c)':>26}")
    for b, (c, nu, stretched_nu, stretched_c) in zip(bins, parameters):
        print(f"{b:3d}  {c:18.2f}  {nu:11.2f}  {f'({stretched_nu:.2f}, {stretched_c:.2f})':>26}")

    test = batches["test"]
    test_scores = np.column_stack([brownian_score(test["X"], b - 1) for b in bins])
    test_outcomes = test["y"].numpy()[:, None]
    test_forecasts = (
        brownian["test"][:, :len(bins)].numpy(),
        *alternative_forecasts(test_scores, parameters.T),
        rnn["test"][:, :len(bins)].numpy(),
    )
    brier = np.column_stack([
        np.square(forecast - test_outcomes).mean(axis=0) for forecast in test_forecasts
    ])
    print_brier_scores(bins, brier)

    splits = ("train", "val", "test")
    bin_index = FORECAST_BIN - 1
    column = bin_index - FORECAST_BINS.start
    pooled_returns = torch.cat([
        batches[split]["X"][:, bin_index, RETURN_INDEX] for split in splits
    ]).numpy() * scale
    pooled_outcomes = np.concatenate([batches[split]["y"].numpy() for split in splits])
    pooled_rnn = np.concatenate([rnn[split][:, column].numpy() for split in splits])
    pooled_brownian = np.concatenate([brownian[split][:, column].numpy() for split in splits])
    # Validation scores are only needed at the plotted forecast bin.
    val_scores = brownian_score(batches["val"]["X"], bin_index)
    pooled_z = np.concatenate((train_scores[-1], val_scores, test_scores[:, -1]))
    pooled_baselines = (pooled_brownian, *alternative_forecasts(pooled_z, parameters[-1]))

    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        plot_response(
            pooled_returns, pooled_rnn, pooled_baselines, pooled_outcomes,
            output_dir / "response_curve.pdf",
        )


if __name__ == "__main__":
    main()
