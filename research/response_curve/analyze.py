"""Save the four-panel bin-29 comparison to ``figures/response_curve.pdf``.

Print training fits, test Brier scores and reductions for forecast bins 24–29.
Plot observed Up shares and mean forecasts in 40 equal-count return bins
across all cycles and print each forecast's mean absolute gap to the shares.
Print how much of the RNN and Brownian log-odds the raw and standardized
returns each explain.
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

# Bin 29 (290 seconds) matches the neuron analysis.
FORECAST_BIN = 29
RETURN_BINS = 40
BASELINE_NAMES = ("Brownian", "Stretched normal", "Student-t", "Stretched Student-t")


def brownian_score(X, b):
    """Compute the standardized Brownian forecast score for one bin.

    Parameters
    ----------
    X : torch.Tensor
        CPU inputs of shape ``(cycles, bins, features)`` in feature order.
    b : int
        Zero-based index of the forecast bin, after the first bin.

    Returns
    -------
    numpy.ndarray
        Standardized projected final return for each cycle.
    """
    n = b + 1
    m = BINS_PER_CYCLE - n
    cumulative = X[:, :n, RETURN_INDEX]
    current = cumulative[:, -1]
    increments = torch.diff(cumulative, dim=1, prepend=torch.zeros_like(cumulative[:, :1]))
    # Use the baseline's sample variance formula, including the move from the open.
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
    """
    def loss(log_parameters, distribution, names):
        parameters = dict(zip(names, np.exp(log_parameters)))
        p = np.clip(distribution.cdf(z, **parameters), 1e-12, 1 - 1e-12)
        return -(outcomes * np.log(p) + (1 - outcomes) * np.log1p(-p)).mean()

    # Each fit has at most two parameters, so no regularization or validation split is needed.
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


def report_brier_reductions(labels, brier, names):
    """Print Brier reductions and the best and second-best model in each row."""
    widths = [max(len(name), 9) for name in names]
    model_names = names[1:]
    print("\nTest Brier reductions (Brownian − model)")
    header = f"{'Bin':>4}" + "".join(f"  {name:>{width}}" for name, width in zip(names, widths))
    print(f"{header}  {'Best':<19}  Second best")

    for label, row in zip(labels, brier):
        baseline = row[0]
        reductions = baseline - row[1:]
        # Rank unrounded reductions, so the marks never reflect rounding ties.
        best, second = sorted(range(len(reductions)), key=lambda i: -reductions[i])[:2]
        values = "".join(
            f"  {value:{width}.6f}" for value, width in zip((baseline, *reductions), widths)
        )
        print(f"{label:>4}{values}  {model_names[best]:<19}  {model_names[second]}")


def binned_r2(values, predictor, bins=RETURN_BINS):
    """Share of variance explained by means within equal-count bins of a predictor.

    Parameters
    ----------
    values : numpy.ndarray
        Quantity to explain, one entry per cycle.
    predictor : numpy.ndarray
        Variable that orders cycles into bins, aligned with ``values``.
    bins : int, default=RETURN_BINS
        Number of equal-count bins.

    Returns
    -------
    float
        ``1 - Var(values - bin mean) / Var(values)``.
    """
    groups = np.array_split(np.argsort(predictor, kind="stable"), bins)
    residuals = np.concatenate([values[indices] - values[indices].mean() for indices in groups])
    return 1 - residuals.var() / values.var()


def plot_response(returns, rnn, baselines, outcomes):
    """Save return-bin averages and print mean absolute gaps to observed Up shares.

    Parameters
    ----------
    returns : numpy.ndarray
        Cumulative return at the forecast bin in basis points for each cycle.
    rnn, outcomes : numpy.ndarray
        RNN Up probabilities and binary Up outcomes aligned with the returns.
    baselines : sequence of numpy.ndarray
        Baseline Up probabilities in ``BASELINE_NAMES`` order, aligned with
        the returns.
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
        # Return bins outside the central range are off-axis.
        ax.set(
            title=name.replace("-t", "-$t$"), xlabel="Cumulative return (bp)",
            xlim=(-12, 12), xticks=[-10, -5, 0, 5, 10],
        )
    axes[0].set(ylabel="Probability of Up", ylim=(0, 1))
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False,
    )
    output_dir = Path(__file__).resolve().parent / "figures"
    output_dir.mkdir(mode=0o700, exist_ok=True)
    fig.savefig(output_dir / "response_curve.pdf")
    plt.close(fig)

    print(f"\nBin {FORECAST_BIN} response curve by cumulative return ({len(returns):,} cycles)")
    print(f"Mean absolute gap to observed Up share (all {len(return_groups)} equal-count return bins)")
    for name, forecast in zip(("RNN", *BASELINE_NAMES), (recurrent, *group_baselines)):
        print(f"{name:<19} {np.abs(forecast - observed).mean():.4f}")


def main():
    """Fit the CDFs, report test Brier scores, and save the table and figure."""
    torch.set_num_threads(1)
    results = load_results()
    configuration, *_ = select_configuration(results)
    seed = select_seed(results["training"], configuration)
    key = (*configuration, seed)
    rnn, brownian = results["forecasts"][key], results["forecasts"][("brownian",)]
    batches, scale = results["batches"], results["scaling"]["return_rms"] * 1e4
    del results

    splits = ("train", "val", "test")
    bins = range(FORECAST_BINS.start + 1, FORECAST_BIN + 1)
    scores = {
        split: np.column_stack([brownian_score(batches[split]["X"], b - 1) for b in bins])
        for split in splits
    }
    outcomes = {split: batches[split]["y"].numpy() for split in splits}
    for split in splits:
        np.testing.assert_allclose(
            norm.cdf(scores[split]), brownian[split][:, :len(bins)].numpy(), atol=1e-6, rtol=0,
        )

    parameters = np.array([fit_alternatives(z, outcomes["train"]) for z in scores["train"].T])
    print("Training fits by forecast bin")
    print(f"{'Bin':>3}  {'Stretched normal c':>18}  {'Student-t ν':>11}  {'Stretched Student-t (ν, c)':>26}")
    for b, (c, nu, stretched_nu, stretched_c) in zip(bins, parameters):
        print(f"{b:3d}  {c:18.2f}  {nu:11.2f}  {f'({stretched_nu:.2f}, {stretched_c:.2f})':>26}")

    test_forecasts = (
        brownian["test"][:, :len(bins)].numpy(),
        *alternative_forecasts(scores["test"], parameters.T),
        rnn["test"][:, :len(bins)].numpy(),
    )
    brier = np.column_stack([
        np.square(forecast - outcomes["test"][:, None]).mean(axis=0)
        for forecast in test_forecasts
    ])
    labels = (*bins, "Mean")
    brier = np.vstack((brier, brier.mean(axis=0)))
    names = (*BASELINE_NAMES, "RNN")
    widths = [max(len(name), 6) for name in names]
    print("\nTest Brier scores")
    print(f"{'Bin':>4}" + "".join(f"  {name:>{width}}" for name, width in zip(names, widths)))
    for label, row in zip(labels, brier):
        print(f"{label:>4}" + "".join(f"  {value:{width}.4f}" for value, width in zip(row, widths)))
    report_brier_reductions(labels, brier, names)

    column = FORECAST_BIN - 1 - FORECAST_BINS.start
    pooled_returns = torch.cat([
        batches[split]["X"][:, FORECAST_BIN - 1, RETURN_INDEX] for split in splits
    ]).numpy() * scale
    pooled_rnn = np.concatenate([rnn[split][:, column].numpy() for split in splits])
    pooled_brownian = np.concatenate([brownian[split][:, column].numpy() for split in splits])
    pooled_z = np.concatenate([scores[split][:, -1] for split in splits])
    pooled_baselines = (pooled_brownian, *alternative_forecasts(pooled_z, parameters[-1]))
    with plt.rc_context(PLOT_STYLE):
        plot_response(pooled_returns, pooled_rnn, pooled_baselines, np.concatenate(tuple(outcomes.values())))

    # Which input drives each forecast: the raw return or the standardized return z?
    print(f"\nBin {FORECAST_BIN} log-odds R² by {RETURN_BINS} equal-count bins (raw return | standardized return z)")
    for name, forecast in (("RNN", pooled_rnn), ("Brownian", pooled_brownian)):
        forecast = np.clip(forecast.astype(np.float64), 1e-9, 1 - 1e-9)
        log_odds = np.log(forecast / (1 - forecast))
        print(f"{name:<9} {binned_r2(log_odds, pooled_returns):.3f} | {binned_r2(log_odds, pooled_z):.3f}")


if __name__ == "__main__":
    main()
