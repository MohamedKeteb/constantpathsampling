"""Stratified unbiased path sampling for logistic cross-validation with PGG."""

import numpy as np
import pandas as pd

from experiments.bayesian_cv import (
    make_coupled_pgg_laplace_step,
    make_logistic_cv_path,
    make_pgg_laplace_step,
)
from unbiased_mcmc.SUPS import neyman_allocation
from unbiased_mcmc.umcmc import coupled_chain, unbiased_estimator


def _integer(value, name, minimum):
    if not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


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


def _validate_data(X, y):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or min(X.shape) == 0 or not np.isfinite(X).all():
        raise ValueError("X must be a non-empty, finite design matrix.")
    if y.shape != (X.shape[0],) or not np.isin(y, [0, 1]).all():
        raise ValueError("y must be a vector of binary responses matching X.")
    return X, y


def _make_E_lambda(X, y, hold_out):
    X, y = _validate_data(X, y)
    _, dlog_pi_lambda = make_logistic_cv_path(X, y, hold_out)

    def evaluate(lam, k, m, lag, rng):
        kernel, coupled_kernel, initial = _make_umcmc_kernels(X, y, hold_out, lam, rng)

        def observables(beta):
            return dlog_pi_lambda(beta, lam)

        result = unbiased_estimator(
            kernel, coupled_kernel, initial, h=[observables], k=k, m=m, lag=lag,
        )
        return float(result["uestimator"][0]), int(result["cost"])

    return evaluate


def E_lambda(lam, X, y, hold_out, k, m, lag=1, *, rng=None):
    """Estimate E_pi_lambda[d_lambda log pi_tilde_lambda] and return its cost.

    Both chains start at zero. Cost counts marginal Gibbs transitions,
    with two for a coupled step before meeting.
    """
    if not 0 <= lam <= 1:
        raise ValueError("lam must be in [0, 1].")
    k = _integer(k, "k", 0)
    m = _integer(m, "m", k)
    lag = _integer(lag, "lag", 1)
    return _make_E_lambda(X, y, hold_out)(lam, k, m, lag, np.random.default_rng(rng))


def _grid_values(value, grid, name, minimum):
    values = np.asarray(value)
    if values.ndim == 0:
        values = np.repeat(values, grid.size)
    if values.shape != grid.shape:
        raise ValueError(f"{name} must be a scalar or have one value per grid point.")
    return np.array([_integer(item, name, minimum) for item in values])


def tune_km_grid(X, y, hold_out, lambda_grid, lag=1, nrep=100, *, rng=None):
    """Tune k and m using the same meeting-time rule as the Gaussian example.

    Return the grids, mean meeting times, and a DataFrame compatible with
    unbiased_mcmc.tune_umcmc.plot_km_grid. Each run continues until meeting.
    """
    X, y = _validate_data(X, y)
    grid = np.asarray(lambda_grid, dtype=float)
    if (grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all()
            or np.any((grid < 0) | (grid > 1)) or np.any(np.diff(grid) <= 0)):
        raise ValueError("lambda_grid must be a strictly increasing grid in [0, 1].")
    lags = _grid_values(lag, grid, "lag", 1)
    nrep = _integer(nrep, "nrep", 1)
    rng = np.random.default_rng(rng)
    meeting_times = np.empty((grid.size, nrep), dtype=int)

    for index, (lam, lag_lam) in enumerate(zip(grid, lags)):
        kernel, coupled_kernel, initial = _make_umcmc_kernels(X, y, hold_out, lam, rng)
        for rep in range(nrep):
            result = coupled_chain(kernel, coupled_kernel, initial, k=0, lag=lag_lam)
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


def SUPS_estimator(
    X, y, hold_out, lambda_grid, M, k_grid, m_grid, lag=1, *,
    N_pilot=10, rng=None, return_details=False,
):
    """Estimate the path integral with uniform draws and Neyman allocation.

    M counts production estimates. Each bin gets N_pilot separate estimates
    to learn its standard deviation. The returned cost includes both stages.
    Tuning values are scalars or arrays indexed by the nearest grid point,
    as in unbiased_mcmc.UPS.E_lambda.
    """
    grid = np.asarray(lambda_grid, dtype=float)
    if (grid.ndim != 1 or grid.size < 2 or not np.isfinite(grid).all()
            or grid[0] != 0 or grid[-1] != 1 or np.any(np.diff(grid) <= 0)):
        raise ValueError("lambda_grid must be strictly increasing from 0 to 1.")
    widths = np.diff(grid)
    M = _integer(M, "M", widths.size)
    N_pilot = _integer(N_pilot, "N_pilot", 2)
    k_values = _grid_values(k_grid, grid, "k_grid", 0)
    m_values = _grid_values(m_grid, grid, "m_grid", 0)
    lags = _grid_values(lag, grid, "lag", 1)
    if np.any(m_values < k_values):
        raise ValueError("m_grid must be at least k_grid at every grid point.")

    evaluate = _make_E_lambda(X, y, hold_out)
    rng = np.random.default_rng(rng)

    def sample_bin(index, size):
        estimates = np.empty(size)
        cost = 0
        for draw, lam in enumerate(rng.uniform(grid[index], grid[index + 1], size)):
            nearest = np.argmin(np.abs(grid - lam))
            estimates[draw], run_cost = evaluate(
                lam, k_values[nearest], m_values[nearest], lags[nearest], rng,
            )
            cost += run_cost
        return estimates, cost

    sigma = np.empty(widths.size)
    pilot_cost = 0
    for index in range(widths.size):
        estimates, cost = sample_bin(index, N_pilot)
        sigma[index] = estimates.std(ddof=1)
        pilot_cost += cost

    budget = neyman_allocation(grid, sigma, M)

    bin_means = np.empty(widths.size)
    production_cost = 0
    for index, count in enumerate(budget):
        estimates, cost = sample_bin(index, count)
        bin_means[index] = estimates.mean()
        production_cost += cost

    estimate = float(widths @ bin_means)
    total_cost = pilot_cost + production_cost
    if return_details:
        return estimate, total_cost, {
            "budget": budget,
            "sigma": sigma,
            "bin_means": bin_means,
            "pilot_cost": pilot_cost,
            "production_cost": production_cost,
        }
    return estimate, total_cost
