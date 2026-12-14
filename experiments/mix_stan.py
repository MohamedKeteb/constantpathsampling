"""Stan HMC/NUTS sampling and time matching for the logistic LOO mixture."""

from pathlib import Path
from tempfile import gettempdir
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.mix_pgg import (
    compute_mix_pgg_loo_log_scores,
    mix_loo_log_scores_from_draws,
)


_STAN_MODEL = """
data {
  int<lower=1> n;
  int<lower=1> p;
  matrix[n, p] X;
  array[n] int<lower=0, upper=1> y;
}
parameters {
  vector[p] beta;
}
model {
  vector[n] eta = X * beta;
  vector[n] log_lik;
  for (i in 1:n)
    log_lik[i] = bernoulli_logit_lpmf(y[i] | eta[i]);
  beta ~ double_exponential(0, sqrt(50.0 / p));
  target += sum(log_lik) + log_sum_exp(-log_lik);
}
"""


def compile_mix_stan():
    """Compile the mixture model once, outside the timed runs."""
    from cmdstanpy import CmdStanModel

    stan_file = Path(gettempdir()) / "constantpathsampling" / "mix_logistic_loo.stan"
    stan_file.parent.mkdir(parents=True, exist_ok=True)
    if not stan_file.exists() or stan_file.read_text() != _STAN_MODEL:
        stan_file.write_text(_STAN_MODEL)
    return CmdStanModel(stan_file=stan_file)


def compute_mix_stan_loo_log_scores(model, X, y, M, *, rng=None):
    """Run one chain of M total iterations and score its post-warmup draws."""
    X = np.asarray(X, dtype=float)
    rng = np.random.default_rng(rng)
    warmup = M // 2
    fit = model.sample(
        data={"n": len(X), "p": X.shape[1], "X": X, "y": np.asarray(y, dtype=int)},
        chains=1, parallel_chains=1, iter_warmup=warmup, iter_sampling=M - warmup,
        seed=int(rng.integers(1, 2**31)), show_progress=False, show_console=False,
    )
    return mix_loo_log_scores_from_draws(X, y, fit.stan_variable("beta"))


def _timed_scores(compute, *args, rng):
    start = perf_counter()
    scores = compute(*args, rng=rng)
    return scores, perf_counter() - start


def match_mix_stan_iterations(
    model, X, y, M, *, hmc_start=200, pilot_reps=3, max_trials=8,
    tolerance=0.1, rng=None,
):
    """Match median end-to-end times, with compilation outside the timing."""
    rng = np.random.default_rng(rng)
    target = np.median([
        _timed_scores(compute_mix_pgg_loo_log_scores, X, y, M, rng=rng)[1]
        for _ in range(pilot_reps)
    ])
    timings = {}
    iterations = max(40, hmc_start)
    for _ in range(max_trials):
        timings[iterations] = np.median([
            _timed_scores(compute_mix_stan_loo_log_scores, model, X, y, iterations, rng=rng)[1]
            for _ in range(pilot_reps)
        ])
        elapsed = timings[iterations]
        if abs(elapsed / target - 1) <= tolerance:
            break
        # Bound each adjustment to limit the effect of noisy timing measurements.
        factor = np.clip(target / elapsed, 0.25, 4)
        candidate = max(40, round(iterations * factor))
        if candidate in timings:
            break
        iterations = candidate

    matched = min(timings, key=lambda count: abs(timings[count] - target))
    return {
        "M_pgg": M, "M_stan": matched,
        "pgg_seconds": target, "stan_seconds": timings[matched],
        "matched": abs(timings[matched] / target - 1) <= tolerance,
    }


def compare_mix_sampler_mse(model, X, y, reference, calibration, *, nrep=50, rng=None):
    """Run fresh chains and summarize pointwise MSE and mean time per method."""
    rng = np.random.default_rng(rng)
    rows = []
    for method, compute, args in (
        ("Mixture IS–PGG", compute_mix_pgg_loo_log_scores, (X, y, calibration["M_pgg"])),
        ("Mixture IS–Stan", compute_mix_stan_loo_log_scores, (model, X, y, calibration["M_stan"])),
    ):
        for rep in range(nrep):
            scores, seconds = _timed_scores(compute, *args, rng=rng)
            for index, (score, truth) in enumerate(zip(scores, reference)):
                rows.append((method, rep, index, score, (score - truth)**2, seconds))
    runs = pd.DataFrame(
        rows, columns=["method", "rep", "index", "log_score", "squared_error", "seconds"],
    )
    summary = runs.groupby(["method", "index"], as_index=False).agg(
        mse=("squared_error", "mean"),
        mean_seconds=("seconds", "mean"),
    )
    return summary, runs


def compare_mix_sampler_mse_grid(
    model, X, y, reference, M_grid, *, indices=(1, 15, 28), nrep=50,
    hmc_start=200, pilot_reps=3, max_trials=8, tolerance=0.1, rng=None,
):
    """Calibrate Stan per PGG budget and estimate pointwise MSE on fresh chains."""
    rng = np.random.default_rng(rng)
    calibrations = []
    summaries = []
    for M in sorted(set(M_grid)):
        calibration = match_mix_stan_iterations(
            model, X, y, M, hmc_start=hmc_start, pilot_reps=pilot_reps,
            max_trials=max_trials, tolerance=tolerance, rng=rng,
        )
        summary, _ = compare_mix_sampler_mse(
            model, X, y, reference, calibration, nrep=nrep, rng=rng,
        )
        calibrations.append(calibration)
        summaries.append(summary.loc[summary["index"].isin(indices)].assign(**calibration))
    return pd.concat(summaries, ignore_index=True), pd.DataFrame(calibrations)


def plot_mix_sampler_mse_grid(summary):
    """Plot each patient's MSE against the matched PGG budget on log-log axes."""
    from plotnine import labs

    from experiments.bayesian_cv import _plot_sups_loo_mse

    colors = {"Mixture IS–PGG": "black", "Mixture IS–Stan": "#0072B2"}
    return {
        index: _plot_sups_loo_mse(
            data.rename(columns={"M_pgg": "mean_cost"}),
            method_column="method", method_colors=colors,
        ) + labs(x="PGG budget (M)")
        for index, data in summary.groupby("index")
    }


def plot_mix_sampler_boxplots(runs, reference, calibration, *, indices=(1, 15, 28), nrep=None):
    """Plot PGG and Stan log-LOO errors for the selected patients in one panel."""
    from experiments.compare_sups_mix import _plot_loo_error_boxplots

    methods = ("Mixture IS–PGG", "Mixture IS–Stan")
    indices = tuple(dict.fromkeys(indices))
    data = runs.loc[runs["index"].isin(indices)].copy()
    if nrep is not None:
        if nrep < 1:
            raise ValueError("nrep must be positive.")
        expected = pd.MultiIndex.from_product([indices, methods], names=["index", "method"])
        data = data.loc[data["rep"] < nrep].copy()
        counts = data.groupby(["index", "method"], observed=True)["rep"].nunique()
        available = counts.reindex(expected, fill_value=0)
        if not available.eq(nrep).all():
            raise ValueError(
                f"Requested nrep={nrep}, but only {available.min()} matching repetitions "
                "are available for the least represented patient and sampler. "
                "Use a smaller nrep or rerun compare_mix_sampler_mse with more repetitions."
            )

    data["error"] = data["log_score"] - np.asarray(reference)[data["index"].to_numpy(dtype=int)]
    labels = {
        methods[0]: f"PGG (M = {calibration['M_pgg']:,})",
        methods[1]: f"Stan (M = {calibration['M_stan']:,})",
    }
    return _plot_loo_error_boxplots(data, methods, labels=labels)
