"""Stratified unbiased path sampling for logistic cross-validation with PGG."""

import numpy as np
import pandas as pd

from experiments.bayesian_cv import (
    make_coupled_pgg_laplace_step,
    make_logistic_cv_path,
    make_pgg_laplace_step,
)
from unbiased_mcmc.umcmc import coupled_chain, unbiased_estimator


def _make_umcmc_kernels(X, y, hold_out, lam, rng):
    step = make_pgg_laplace_step(X, y, lam=lam, hold_out=hold_out)
    coupled_step = make_coupled_pgg_laplace_step(X, y, lam=lam, hold_out=hold_out)

    # The shared UMCMC driver carries an MH log density as an extra field.
    # The PGG transitions only need the coefficient vectors.
    def initial():
        return np.zeros(X.shape[1]), None

    def kernel(beta, _log_density):
        return step(beta, rng), None

    def coupled_kernel(beta, _log_density, beta_tilde, _log_density_tilde):
        left, right = coupled_step(beta, beta_tilde, rng)
        return left, None, right, None

    return kernel, coupled_kernel, initial


def E_lambda(lam, X, y, hold_out, k, m, *, lag=1, rng=None):
    """Estimate the path integrand and return its Gibbs transition cost."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rng = np.random.default_rng(rng)
    _, dlog_pi_lambda = make_logistic_cv_path(X, y, hold_out)
    kernel, coupled_kernel, initial = _make_umcmc_kernels(X, y, hold_out, lam, rng)
    result = unbiased_estimator(
        kernel, coupled_kernel, initial,
        h=[lambda beta: dlog_pi_lambda(beta, lam)], k=k, m=m, lag=lag,
    )
    return float(result["uestimator"][0]), int(result["cost"])


def tune_km_grid(X, y, hold_out, lambda_grid, nrep=100, *, rng=None):
    """Tune k and m using the same meeting-time rule as the Gaussian example.

    Return the grids, mean meeting times, and a DataFrame compatible with
    unbiased_mcmc.tune_umcmc.plot_km_grid. Each run continues until meeting.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    grid = np.asarray(lambda_grid, dtype=float)
    if (grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all()
            or np.any((grid < 0) | (grid > 1)) or np.any(np.diff(grid) <= 0)):
        raise ValueError("lambda_grid must be a strictly increasing grid in [0, 1].")
    rng = np.random.default_rng(rng)
    meeting_times = np.empty((grid.size, nrep), dtype=int)

    for index, lam in enumerate(grid):
        kernel, coupled_kernel, initial = _make_umcmc_kernels(X, y, hold_out, lam, rng)
        for rep in range(nrep):
            result = coupled_chain(kernel, coupled_kernel, initial, k=0, lag=1)
            meeting_times[index, rep] = result["meetingtime"]

    k_grid = np.floor(np.quantile(meeting_times, 0.99, axis=1)).astype(int)
    meantau = meeting_times.mean(axis=1)
    m_grid = (
        5 * k_grid.max() + np.floor(meantau.max()) - np.floor(meantau)
    ).astype(int)
    meetings_df = pd.DataFrame({
        "ilambda": np.repeat(np.arange(grid.size), nrep),
        "lambda": np.repeat(grid, nrep),
        "meetings": meeting_times.ravel(),
    })
    return {
        "k_grid": k_grid,
        "m_grid": m_grid,
        "meetings_df": meetings_df,
        "meantau": meantau,
    }


def _sample_sups_bins(X, y, hold_out, lambda_grid, counts, k_grid, m_grid, rng, *, lag=1):
    grid = np.asarray(lambda_grid, dtype=float)
    k_values = np.broadcast_to(np.asarray(k_grid, dtype=int), grid.shape)
    m_values = np.broadcast_to(np.asarray(m_grid, dtype=int), grid.shape)
    lags = np.broadcast_to(np.asarray(lag, dtype=int), grid.shape)

    rng = np.random.default_rng(rng)
    for index, count in enumerate(counts):
        estimates = np.empty(count)
        cost = 0
        for draw, lam in enumerate(rng.uniform(grid[index], grid[index + 1], count)):
            nearest = np.argmin(np.abs(grid - lam))
            estimates[draw], run_cost = E_lambda(
                lam, X, y, hold_out, k_values[nearest], m_values[nearest],
                lag=lags[nearest], rng=rng,
            )
            cost += run_cost
        yield estimates, cost


def estimate_sups_sigma(
    X, y, hold_out, lambda_grid, k_grid, m_grid, *, N_pilot=10, rng=None,
):
    """Estimate each bin's standard deviation and return the pilot cost."""
    counts = np.full(len(lambda_grid) - 1, N_pilot, dtype=int)
    sigma = np.empty(counts.size)
    pilot_cost = 0
    for index, (estimates, cost) in enumerate(_sample_sups_bins(
        X, y, hold_out, lambda_grid, counts, k_grid, m_grid, rng,
    )):
        sigma[index] = estimates.std(ddof=1)
        pilot_cost += cost
    return sigma, pilot_cost


def SUPS_estimator(
    X, y, hold_out, lambda_grid, budget, k_grid, m_grid, lag=1, *,
    rng=None, return_details=False,
):
    """Estimate the path integral using the supplied production counts per bin.

    The lag can be a scalar or one value per lambda grid point. Each draw uses
    the tuning values of the nearest grid point.
    """
    widths = np.diff(np.asarray(lambda_grid, dtype=float))
    budget = np.asarray(budget, dtype=int)
    if budget.shape != widths.shape or np.any(budget < 1):
        raise ValueError("budget must contain a positive count per lambda interval.")

    bin_means = np.empty(widths.size)
    production_cost = 0
    for index, (estimates, cost) in enumerate(_sample_sups_bins(
        X, y, hold_out, lambda_grid, budget, k_grid, m_grid, rng, lag=lag,
    )):
        bin_means[index] = estimates.mean()
        production_cost += cost

    estimate = float(widths @ bin_means)
    if return_details:
        return estimate, production_cost, {
            "budget": budget,
            "bin_means": bin_means,
            "production_cost": production_cost,
        }
    return estimate, production_cost
