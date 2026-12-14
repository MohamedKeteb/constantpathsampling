"""Logistic cross-validation paths, coupled Gibbs sampling, and meeting times."""


import numpy as np
import pandas as pd
import plotnine as p9
from polyagamma import random_polyagamma
from scipy.linalg import cho_solve, solve_triangular
from scipy.special import expit
from tqdm.auto import tqdm


def make_logistic_cv_path(X, y, hold_out):
    """Build the log target and its lambda derivative for a held-out group."""
    held_out = np.atleast_1d(hold_out)
    if (
        held_out.ndim != 1
        or held_out.size == 0
        or not np.issubdtype(held_out.dtype, np.integer)
    ):
        raise ValueError("hold_out must contain one or more integer row indices.")
    if np.any((held_out < 0) | (held_out >= len(y))):
        raise IndexError("hold_out contains an out-of-range row index.")

    # Use a mask so each held-out patient contributes once.
    is_held_out = np.zeros(len(y), dtype=bool)
    is_held_out[held_out] = True
    X_train, X_test = X[~is_held_out], X[is_held_out]
    train_sign = 1 - 2 * y[~is_held_out]
    test_sign = 1 - 2 * y[is_held_out]

    # Count all coefficients, including the intercept.
    prior_scale = np.sqrt(50.0 / X.shape[1])
    def log_pi_lambda(beta, lam):
        """Evaluate the unnormalized log posterior along the path."""
        signed_train = (beta @ X_train.T) * train_sign
        signed_test = (beta @ X_test.T) * test_sign

        # Independent zero-centered Laplace priors, up to an additive constant.
        log_prior = -np.abs(beta).sum(axis=-1) / prior_scale
        log_train = -np.logaddexp(0.0, signed_train).sum(axis=-1)
        log_test = -np.logaddexp(0.0, lam * signed_test).sum(axis=-1)
        return log_prior + log_train + log_test

    def dlog_pi_lambda(beta, lam):
        """Differentiate the unnormalized log posterior with respect to lambda."""
        signed_test = (beta @ X_test.T) * test_sign
        return (-signed_test * expit(lam * signed_test)).sum(axis=-1)

    return log_pi_lambda, dlog_pi_lambda


def _draw_prior_precision(abs_beta, b, rng):
    """Draw the Laplace prior precision using a stable inverse-Gaussian root."""
    rate = b * np.asarray(abs_beta)
    normal_sq = (b * rng.standard_normal(rate.shape)) ** 2
    with np.errstate(divide="ignore"):
        # Rationalize the smaller root to avoid cancellation as beta tends to zero.
        root = 2.0 / (2.0 * rate + normal_sq + np.sqrt(normal_sq * (normal_sq + 4.0 * rate)))
        scaled_root = np.multiply(rate, root, where=rate != 0, out=np.zeros_like(rate))
    use_larger_root = rng.random(rate.shape) * (1.0 + scaled_root) > 1.0
    # At beta = 0 the smaller root already is the reciprocal gamma draw.
    return np.divide(
        root, scaled_root**2, where=use_larger_root, out=np.array(root),
    )


def make_pgg_laplace_step(X, y, lam, hold_out):
    """Build one Gibbs transition for the logistic path with Laplace priors."""
    X_lam = np.array(X, dtype=float, copy=True)
    y = np.asarray(y, dtype=float)
    p = X_lam.shape[1]
    b = np.sqrt(50.0 / p)

    # Scale each held-out row once, including its intercept.
    held_out = np.atleast_1d(hold_out)
    if held_out.size:
        if held_out.ndim != 1 or not np.issubdtype(held_out.dtype, np.integer):
            raise ValueError("hold_out must contain integer row indices.")
        if np.any((held_out < 0) | (held_out >= len(y))):
            raise IndexError("hold_out contains an out-of-range row index.")
        X_lam[np.unique(held_out)] *= lam

    rhs = X_lam.T @ (y - 0.5)
    diag = np.diag_indices(p)

    def step(beta, rng):
        """Draw the latent variables and then update beta."""
        # Draw one Pólya–Gamma variable per observation.
        omega = random_polyagamma(
            h=1.0, z=np.abs(X_lam @ beta), method="devroye", random_state=rng
        )

        u = _draw_prior_precision(np.abs(beta), b, rng)

        # Sample from the Gaussian conditional using its precision factor.
        Q = X_lam.T @ (omega[:, None] * X_lam)
        Q[diag] += u
        L = np.linalg.cholesky(Q)
        mean = cho_solve((L, True), rhs)
        noise = solve_triangular(L.T, rng.standard_normal(p), lower=False)
        return mean + noise

    return step


def sample_pgg_laplace(X, y, n_draws, lam, hold_out=(), seed=None):
    """Run the Gibbs chain and return the retained coefficient draws."""
    rng = np.random.default_rng(seed)
    step = make_pgg_laplace_step(X, y, lam=lam, hold_out=hold_out)
    p = X.shape[1]
    beta = np.zeros(p)
    draws = np.empty((n_draws, p))

    for t in range(n_draws):
        beta = step(beta, rng)
        draws[t] = beta

    return draws


def _thorisson(draw_left, draw_right, log_right_over_left, rng):
    """Couple two scalar distributions using their normalized log-density ratio."""
    left = draw_left()
    if -rng.exponential() <= log_right_over_left(left):
        return left, left

    while True:
        right = draw_right()
        if -rng.exponential() > -log_right_over_left(right):
            return left, right


def _couple_pg(left_tilt, right_tilt, rng):
    def draw(tilt):
        return random_polyagamma(
            h=1.0, z=tilt, method="devroye", random_state=rng
        )

    if left_tilt == right_tilt:
        value = draw(left_tilt)
        return value, value

    # log(cosh(c)) = logaddexp(c, -c) - log(2).
    # The log(2) terms and the PG(1, 0) density cancel in the ratio.
    log_normalizer_ratio = (
        np.logaddexp(right_tilt / 2, -right_tilt / 2)
        - np.logaddexp(left_tilt / 2, -left_tilt / 2)
    )
    tilt_sq_diff = (right_tilt - left_tilt) * (right_tilt + left_tilt)

    return _thorisson(
        lambda: draw(left_tilt),
        lambda: draw(right_tilt),
        lambda omega: log_normalizer_ratio - 0.5 * tilt_sq_diff * omega,
        rng,
    )


def _couple_prior_precision(left_abs_beta, right_abs_beta, b, rng):
    def draw(abs_beta):
        return float(_draw_prior_precision(abs_beta, b, rng))

    if left_abs_beta == right_abs_beta:
        value = draw(left_abs_beta)
        return value, value

    abs_diff = right_abs_beta - left_abs_beta
    beta_sq_diff = abs_diff * (right_abs_beta + left_abs_beta)

    # This ratio also applies when one coefficient is exactly zero.
    return _thorisson(
        lambda: draw(left_abs_beta),
        lambda: draw(right_abs_beta),
        lambda u: abs_diff / b - 0.5 * beta_sq_diff * u,
        rng,
    )


def _couple_gaussians(left_mean, left_Q, left_L, right_mean, right_Q, right_L, rng):
    """Corenflos–Särkkä rejection coupling with an isotropic proposal."""
    p = left_mean.size

    def draw_target(mean, L):
        return mean + solve_triangular(
            L.T, rng.standard_normal(p), lower=False
        )

    # The common proposal covariance is I / proposal_precision.
    # This dominates both target covariances in the positive-semidefinite order.
    proposal_precision = min(
        np.linalg.eigvalsh(left_Q)[0],
        np.linalg.eigvalsh(right_Q)[0],
    )
    if proposal_precision <= 0.0:
        raise np.linalg.LinAlgError("Could not compute a positive proposal precision.")

    proposal_sd = 1.0 / np.sqrt(proposal_precision)
    left_gap = left_Q - proposal_precision * np.eye(p)
    right_gap = right_Q - proposal_precision * np.eye(p)

    # Whitened difference between the two proposal means.
    shift = (left_mean - right_mean) / proposal_sd
    distance = np.linalg.norm(shift)
    if distance > 0.0:
        direction = shift / distance

    while True:
        z = rng.standard_normal(p)
        left = left_mean + proposal_sd * z

        # Reflection-maximal coupling of the equal-covariance proposals.
        if distance == 0.0:
            right = left
        else:
            projection = z @ direction
            log_ratio = -distance * (projection + 0.5 * distance)
            if -rng.exponential() <= log_ratio:
                right = left
            else:
                reflected = z - 2.0 * projection * direction
                right = right_mean + proposal_sd * reflected

        # The determinant terms cancel against the rejection envelopes.
        left_delta = left - left_mean
        right_delta = right - right_mean
        left_log_accept = min(0.0, -0.5 * (left_delta @ left_gap @ left_delta))
        right_log_accept = min(0.0, -0.5 * (right_delta @ right_gap @ right_delta))

        log_uniform = -rng.exponential()
        left_accepts = log_uniform <= left_log_accept
        right_accepts = log_uniform <= right_log_accept

        if left_accepts and right_accepts:
            return left, right
        if left_accepts:
            return left, draw_target(right_mean, right_L)
        if right_accepts:
            return draw_target(left_mean, left_L), right


_MEETING_LABELS = {
    "auxiliaires_identiques": "Identical auxiliary variables",
    "gaussien_auxiliaires_differents": "Gaussian coupling with different auxiliaries",
    "premiere_comparaison": "Equal at the first comparison",
}


def make_coupled_pgg_laplace_step(X, y, lam=1.0, hold_out=()):
    """Return one coupled Gibbs transition at a fixed lambda."""
    single_step = make_pgg_laplace_step(X, y, lam=lam, hold_out=hold_out)

    X_lam = np.array(X, dtype=float, copy=True)
    y = np.asarray(y, dtype=float)
    held_out = np.atleast_1d(hold_out)
    if held_out.size:
        X_lam[np.unique(held_out)] *= lam

    n, p = X_lam.shape
    b = np.sqrt(50.0 / p)
    rhs = X_lam.T @ (y - 0.5)
    diag = np.diag_indices(p)

    def gaussian_parameters(omega, u):
        Q = X_lam.T @ (omega[:, None] * X_lam)
        Q = (Q + Q.T) / 2.0
        Q[diag] += u
        L = np.linalg.cholesky(Q)
        mean = cho_solve((L, True), rhs)
        return mean, Q, L

    def coupled_step(beta, beta_tilde, rng, *, diagnostic=None):
        if diagnostic is not None:
            diagnostic["scenario"] = None
        beta = np.asarray(beta, dtype=float)
        beta_tilde = np.asarray(beta_tilde, dtype=float)
        if beta.shape != (p,) or beta_tilde.shape != (p,):
            raise ValueError(f"Both beta vectors must have shape ({p},).")

        if np.array_equal(beta, beta_tilde):
            new_beta = single_step(beta, rng)
            return new_beta, new_beta.copy()

        left_tilts = np.abs(X_lam @ beta)
        right_tilts = np.abs(X_lam @ beta_tilde)
        left_omega = np.empty(n)
        right_omega = np.empty(n)
        for i in range(n):
            left_omega[i], right_omega[i] = _couple_pg(
                left_tilts[i], right_tilts[i], rng
            )

        left_u = np.empty(p)
        right_u = np.empty(p)
        for j in range(p):
            left_u[j], right_u[j] = _couple_prior_precision(
                abs(beta[j]), abs(beta_tilde[j]), b, rng
            )

        left_mean, left_Q, left_L = gaussian_parameters(left_omega, left_u)
        if np.array_equal(left_omega, right_omega) and np.array_equal(left_u, right_u):
            new_beta = left_mean + solve_triangular(
                left_L.T, rng.standard_normal(p), lower=False
            )
            if diagnostic is not None:
                diagnostic["scenario"] = "auxiliaires_identiques"
            return new_beta, new_beta.copy()

        right_mean, right_Q, right_L = gaussian_parameters(right_omega, right_u)
        left, right = _couple_gaussians(
            left_mean, left_Q, left_L, right_mean, right_Q, right_L, rng
        )
        if diagnostic is not None and np.array_equal(left, right):
            diagnostic["scenario"] = "gaussien_auxiliaires_differents"
        return left, right

    return coupled_step


def sample_pgg_laplace_meeting_times(
    X, y, beta0, beta_tilde0, n_rep=200, max_steps=1_000,
    lam=1.0, hold_out=(), seed=None, *, return_scenarios=False,
):
    """Return meeting times and an indicator of observed meetings.

    Compare beta[t] with beta_tilde[t - 1].
    For a censored run, time is max_steps and observed is False.
    With return_scenarios=True, also return one scenario per run.
    """
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1.")

    p = np.asarray(X).shape[1]
    beta0 = np.asarray(beta0, dtype=float)
    beta_tilde0 = np.asarray(beta_tilde0, dtype=float)
    if beta0.shape != (p,) or beta_tilde0.shape != (p,):
        raise ValueError(f"Both initial vectors must have shape ({p},).")

    rng = np.random.default_rng(seed)
    single_step = make_pgg_laplace_step(X, y, lam=lam, hold_out=hold_out)
    coupled_step = make_coupled_pgg_laplace_step(X, y, lam=lam, hold_out=hold_out)
    times = np.full(n_rep, max_steps, dtype=int)
    observed = np.zeros(n_rep, dtype=bool)
    scenarios = np.full(n_rep, "censure", dtype=object)

    for rep in range(n_rep):
        beta = beta0.copy()
        beta_tilde = beta_tilde0.copy()
        diagnostic = {"scenario": None}
        beta = single_step(beta, rng)

        for t in range(1, max_steps + 1):
            if np.array_equal(beta, beta_tilde):
                times[rep] = t
                observed[rep] = True
                scenarios[rep] = diagnostic["scenario"] or "premiere_comparaison"
                break
            if t < max_steps:
                beta, beta_tilde = coupled_step(beta, beta_tilde, rng, diagnostic=diagnostic)

    if return_scenarios:
        return times, observed, scenarios
    return times, observed


def _meeting_plot_theme():
    return p9.theme_minimal() + p9.theme(
        plot_background=p9.element_rect(fill="white", color="none"),
        panel_background=p9.element_rect(fill="white", color="none"),
        legend_background=p9.element_rect(fill="white", color="none"),
        legend_position="inside",
        legend_position_inside=(0.98, 0.98),
        legend_justification_inside=(1, 1),
    )


def plot_pgg_laplace_meeting_times(
    X,
    y,
    n_rep=200,
    max_steps=1_000,
    lam=1.0,
    hold_out=(),
    seed=None,
    *,
    return_scenarios=False,
):
    """Simule et trace les temps de rencontre à retard d'un pas."""
    p = np.asarray(X).shape[1]
    beta0 = np.zeros(p)

    times, observed, scenarios = sample_pgg_laplace_meeting_times(
        X,
        y,
        beta0=beta0,
        beta_tilde0=beta0,
        n_rep=n_rep,
        max_steps=max_steps,
        lam=lam,
        hold_out=hold_out,
        seed=seed,
        return_scenarios=True,
    )

    plot_data = pd.DataFrame({
        "time": times[observed],
        "scenario": [_MEETING_LABELS[scenario] for scenario in scenarios[observed]],
    })

    plot = (
        p9.ggplot(plot_data, p9.aes(x="time"))
        + p9.labs(x="meeting times", y="Total of meetings")
        + _meeting_plot_theme()
    )
    if plot_data.empty:
        plot += p9.annotate("text", x=1, y=0, label="No meetings observed")
    else:
        plot += p9.geom_histogram(
            p9.aes(fill="scenario", color="scenario"), binwidth=1, boundary=0.5,
            position="stack",
        )
        plot += p9.scale_fill_manual(
            values=dict(zip(_MEETING_LABELS.values(), ["#9e9e9e", "white", "#2ca02c"])),
            guide=p9.guide_legend(title=""),
        )
        plot += p9.scale_color_manual(
            values=dict(zip(_MEETING_LABELS.values(), ["white", "black", "white"])),
            guide=p9.guide_legend(title=""),
        )
    plot.show()

    if return_scenarios:
        return times, observed, scenarios
    return times, observed


def plot_coupled_pgg_distance(
    X, y, lam=1.0, hold_out=(), max_steps=1_000, seed=None,
    *, return_scenario=False,
):
    """L2 distance between two coupled Gibbs chains at a fixed lambda."""
    if max_steps < 1:
        raise ValueError("max_steps doit être au moins égal à 1.")

    rng = np.random.default_rng(seed)
    single_step = make_pgg_laplace_step(X, y, lam=lam, hold_out=hold_out)
    coupled_step = make_coupled_pgg_laplace_step(X, y, lam=lam, hold_out=hold_out)

    beta_tilde = np.zeros(np.asarray(X).shape[1])
    beta = single_step(beta_tilde, rng)
    distances = []
    meeting_time = None
    scenario = "censure"
    diagnostic = {"scenario": None}

    for t in range(1, max_steps + 1):
        distances.append(np.linalg.norm(beta - beta_tilde))
        if np.array_equal(beta, beta_tilde):
            meeting_time = t
            scenario = diagnostic["scenario"] or "premiere_comparaison"
            break
        if t < max_steps:
            beta, beta_tilde = coupled_step(beta, beta_tilde, rng, diagnostic=diagnostic)

    iterations = np.arange(1, len(distances) + 1)
    distances = np.asarray(distances)

    plot_data = pd.DataFrame({"iteration": iterations, "distance": distances})
    plot = (
        p9.ggplot(plot_data, p9.aes(x="iteration", y="distance"))
        + p9.geom_point(color="black", size=1.5)
        + p9.labs(x="Iteration", y="L2 distance")
        + _meeting_plot_theme()
    )
    if len(iterations) > 1:
        plot += p9.geom_line(color="black")
    if meeting_time is not None:
        label = _MEETING_LABELS[scenario]
        meeting_data = plot_data.loc[plot_data["iteration"] == meeting_time].assign(
            meeting=label
        )
        plot += p9.geom_point(
            data=meeting_data, mapping=p9.aes(color="meeting"), size=3,
        )
        plot += p9.scale_color_manual(
            values={label: "#d62728"}, guide=p9.guide_legend(title=""),
        )
    plot.show()

    if return_scenario:
        return iterations, distances, meeting_time, scenario
    return iterations, distances, meeting_time


def reference_pgg_loo(X, y, *, atol=1e-5, max_order=32):
    """Return pointwise log predictive densities by deterministic quadrature.

    Intended for small models (at most three coefficients). Both the full
    and leave-one-out likelihoods use the same Laplace prior and design.
    """
    from scipy.special import logsumexp, roots_legendre

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or not (X.shape[0] >= 2 and 1 <= X.shape[1] <= 3):
        raise ValueError("Quadrature requires at least two rows and 1 to 3 coefficients.")
    if not np.isfinite(X).all() or y.shape != (len(X),) or not np.isin(y, [0, 1]).all():
        raise ValueError("Use finite predictors and one binary response per row.")
    if (not np.isfinite(atol) or atol <= 0
            or not isinstance(max_order, (int, np.integer)) or max_order < 8):
        raise ValueError("Use a positive atol and max_order >= 8.")

    n, p = X.shape
    b = np.sqrt(50.0 / p)
    signed_X = (2 * y - 1)[:, None] * X

    # Integrate each Laplace coordinate in units of b, split at zero.
    # Refine the panels near zero for predictors with a large scale.
    panels = []
    for scale in b * np.max(np.abs(X), axis=0):
        first = 1.0 / max(1.0, scale)
        panel_count = 1 + int(np.ceil(np.log2(40 / first) / 2))
        positive = np.r_[0.0, np.geomspace(first, 40.0, panel_count)]
        panels.append(np.r_[-positive[:0:-1], positive])

    previous = None
    orders = sorted(set([4, *range(8, max_order + 1, 8), max_order]))
    for order in orders:
        roots, weights = roots_legendre(order)
        nodes = []
        log_weights = []
        for edges in panels:
            half_width = np.diff(edges) / 2
            midpoint = (edges[:-1] + edges[1:]) / 2
            points = midpoint[:, None] + half_width[:, None] * roots
            nodes.append(points.ravel())
            log_weights.append(
                (np.log(half_width[:, None] * weights / 2) - np.abs(points)).ravel()
            )

        shape = tuple(len(points) for points in nodes)
        node_count = int(np.prod(shape))
        log_evidence = np.full(n + 1, -np.inf)
        for start in range(0, node_count, 16_384):
            indices = np.unravel_index(
                np.arange(start, min(start + 16_384, node_count)), shape
            )
            beta = b * np.column_stack([points[i] for points, i in zip(nodes, indices)])
            log_prior_mass = sum(w[i] for w, i in zip(log_weights, indices))
            predictors = np.einsum("bp,np->bn", beta, signed_X)
            log_lik = -np.logaddexp(0.0, -predictors)
            log_full = log_prior_mass + log_lik.sum(axis=1)
            block = np.r_[logsumexp(log_full), logsumexp(log_full[:, None] - log_lik, axis=0)]
            log_evidence = np.logaddexp(log_evidence, block)

        reference = log_evidence[0] - log_evidence[1:]
        if previous is not None and np.max(np.abs(reference - previous)) <= atol:
            return reference
        previous = reference

    raise RuntimeError("LOO quadrature did not stabilize. Increase max_order or supply a reference.")


def compute_sups_loo_log_mse(
    X, y, lambda_grid, M_grid, nrep=100, *,
    nrep_index=1, N_pilot=10, n_tune=100, reference=None, rng=None,
):
    """Estimate the MSE of the mean negative LOO score using uniform index draws with replacement."""
    rng = np.random.default_rng(rng)
    indices = rng.integers(len(X), size=(nrep, nrep_index))
    return _compute_sups_loo_mse(
        X, y, lambda_grid, M_grid, indices, N_pilot, n_tune, reference, rng,
    )


def compute_sups_full_loo_log_mse(
    X, y, lambda_grid, M_grid, nrep=100, *,
    N_pilot=10, n_tune=100, reference=None, rng=None,
):
    """Estimate the MSE of the mean negative LOO score over all observations."""
    rng = np.random.default_rng(rng)
    indices = np.broadcast_to(np.arange(len(X)), (nrep, len(X)))
    return _compute_sups_loo_mse(
        X, y, lambda_grid, M_grid, indices, N_pilot, n_tune, reference, rng,
        show_index_progress=True,
    )


def compute_sups_pointwise_loo_mse(
    X, y, lambda_grid, M_grid, indices, nrep=100, *,
    N_pilot=10, n_tune=100, reference=None, rng=None,
):
    """Estimate the MSE of the LOO log score for each selected index and budget."""
    reference = reference_pgg_loo(X, y) if reference is None else np.asarray(reference, dtype=float)
    runs, tuning_by_index = _compute_sups_loo_log_scores(
        X, y, indices, lambda_grid, M_grid, nrep=nrep,
        N_pilot=N_pilot, n_tune=n_tune, rng=rng,
    )
    runs["reference_score"] = reference[runs["index"].to_numpy(dtype=int)]
    runs["squared_error"] = (runs["log_score"] - runs["reference_score"]) ** 2
    summary = runs.groupby(["index", "M"], as_index=False).agg(
        mse=("squared_error", "mean"),
        mean_cost=("production_cost", "mean"),
        reference_score=("reference_score", "first"),
    )
    return summary, runs, tuning_by_index


def _compute_sups_loo_mse(
    X, y, lambda_grid, M_grid, indices, N_pilot, n_tune, reference, rng,
    *, show_index_progress=False,
):
    from experiments.CV_umcmc import SUPS_estimator, estimate_sups_sigma, tune_km_grid
    from unbiased_mcmc.SUPS import neyman_allocation

    X = np.asarray(X, dtype=float)
    budgets = np.asarray(M_grid)
    reference = reference_pgg_loo(X, y) if reference is None else np.asarray(reference, dtype=float)
    target = -float(reference.mean())

    tuning_by_index = {}
    sigma_by_index = {}
    budget_by_index_and_M = {}
    rows = []
    for M in np.unique(budgets):
        for rep, held_out_indices in enumerate(
            tqdm(indices, desc=f"M = {M}", unit="rep")
        ):
            integrals = np.empty(held_out_indices.size)
            total_cost = 0
            index_draws = held_out_indices
            if show_index_progress:
                index_draws = tqdm(
                    held_out_indices, desc=f"Indexes (rep {rep + 1})",
                    unit="index", leave=False,
                )
            for draw, index in enumerate(index_draws):
                if index not in tuning_by_index:
                    tuning = tune_km_grid(
                        X, y, hold_out=[index], lambda_grid=lambda_grid,
                        nrep=n_tune, rng=rng,
                    )
                    tuning_by_index[index] = (tuning["k_grid"], tuning["m_grid"])
                k_grid, m_grid = tuning_by_index[index]
                if index not in sigma_by_index:
                    sigma_by_index[index], _ = estimate_sups_sigma(
                        X, y, hold_out=[index], lambda_grid=lambda_grid,
                        k_grid=k_grid, m_grid=m_grid, N_pilot=N_pilot, rng=rng,
                    )
                key = (index, M)
                if key not in budget_by_index_and_M:
                    budget_by_index_and_M[key] = neyman_allocation(
                        lambda_grid, sigma_by_index[index], M,
                    )
                integral, cost = SUPS_estimator(
                    X, y, hold_out=[index], lambda_grid=lambda_grid,
                    budget=budget_by_index_and_M[key],
                    k_grid=k_grid, m_grid=m_grid, rng=rng,
                )
                integrals[draw] = integral
                total_cost += cost
            rows.append((
                M, rep, tuple(held_out_indices.tolist()), -integrals.mean(),
                -reference[held_out_indices].mean(), total_cost,
            ))

    runs = pd.DataFrame(rows, columns=[
        "M", "rep", "hold_out", "mean_negative_sups", "sampled_reference_score", "cost",
    ])
    # At lambda=0 each individual held-out likelihood is 1/2.
    runs["estimate"] = runs["mean_negative_sups"] + np.log(2.0)
    runs["squared_error"] = (runs["estimate"] - target) ** 2
    runs["pointwise_squared_error"] = (runs["estimate"] - runs["sampled_reference_score"]) ** 2
    summary = runs.groupby("M", as_index=False).agg(
        mse=("squared_error", "mean"),
        pointwise_mse=("pointwise_squared_error", "mean"),
        mean_cost=("cost", "mean"),
    )
    summary["reference_score"] = target
    return summary, runs, tuning_by_index


def plot_sups_loo_mse(summary):
    """Plot MSE against mean production cost, separately by index if present."""
    if "index" in summary:
        return {
            index: _plot_sups_loo_mse(index_summary)
            for index, index_summary in summary.groupby("index")
        }
    return _plot_sups_loo_mse(summary)


def _plot_sups_loo_mse(summary, *, method_column=None, method_colors=None):
    plot_data = summary.loc[
        np.isfinite(summary["mean_cost"]) & (summary["mean_cost"] > 0)
        & np.isfinite(summary["mse"]) & (summary["mse"] > 0)
    ]
    cost_breaks = None
    if not plot_data.empty:
        min_exponent = int(np.floor(np.log10(plot_data["mean_cost"].min())))
        max_exponent = int(np.ceil(np.log10(plot_data["mean_cost"].max())))
        if min_exponent == max_exponent:
            max_exponent += 1
        cost_breaks = np.power(10.0, np.arange(min_exponent, max_exponent + 1))
    mapping = p9.aes(x="mean_cost", y="mse")
    if method_column is not None:
        mapping = p9.aes(x="mean_cost", y="mse", color=method_column)
    plot = (
        p9.ggplot(plot_data, mapping)
        + p9.scale_x_log10(breaks=cost_breaks, minor_breaks=[], expand=(0.05, 0, 0.55, 0))
        + p9.scale_y_log10()
        + p9.labs(x="Average cost", y="")
        + p9.theme_classic(base_size=15)
        + p9.theme(
            figure_size=(12, 6),
            axis_text=p9.element_text(size=40),
            axis_title=p9.element_text(size=40),
        )
    )
    if method_column is not None and not plot_data.empty:
        if method_colors is None:
            method_colors = {"SUPS": "black", "Mixture IS": "#0072B2"}
        lines = plot_data.groupby(method_column).filter(lambda group: len(group) > 1)
        if not lines.empty:
            plot += p9.geom_line(data=lines)
        labels = {}
        for method, data in plot_data.groupby(method_column, observed=True):
            labels[method] = method
            if data["mean_cost"].nunique() >= 2:
                slope = np.polyfit(np.log10(data["mean_cost"]), np.log10(data["mse"]), 1)[0]
                labels[method] = f"{method} (slope = {slope:.2f})"
        return (
            plot + p9.geom_point()
            + p9.scale_color_manual(
                values=method_colors, labels=labels,
            )
            + p9.theme(
                legend_position="inside",
                legend_position_inside=(0.98, 0.98),
                legend_justification_inside=(1, 1),
                legend_title=p9.element_blank(),
                legend_text=p9.element_text(size=25),
            )
        )
    if len(plot_data) > 1:
        plot += p9.geom_line(color="black")
    if plot_data["mean_cost"].nunique() >= 2:
        slope = np.polyfit(
            np.log10(plot_data["mean_cost"]), np.log10(plot_data["mse"]), 1,
        )[0]
        endpoint = plot_data.sort_values("mean_cost").iloc[-1]
        plot += p9.annotate(
            "text", x=endpoint["mean_cost"] * 10**0.07, y=endpoint["mse"],
            label=f"Slope = {slope:.2f}", ha="left", size=25,
        )
    if len(plot_data):
        plot += p9.geom_point(color="black")
    else:
        plot += p9.annotate("text", x=1, y=1, label="No positive finite cost and MSE pairs")
    return plot


def compute_sups_loo_log_scores(
    X, y, indices, lambda_grid, M, *, nrep=1, N_pilot=10, n_tune=100, rng=None,
):
    """Estimate nrep LOO log scores per index and budget.

    M can be a single production budget or a sequence of budgets. Tuning and
    pilot draws are shared across budgets for each index.
    """
    scores, _ = _compute_sups_loo_log_scores(
        X, y, indices, lambda_grid, M, nrep=nrep, N_pilot=N_pilot, n_tune=n_tune, rng=rng,
    )
    return scores


def _compute_sups_loo_log_scores(
    X, y, indices, lambda_grid, M, *, nrep, N_pilot, n_tune, rng,
):
    from experiments.CV_umcmc import SUPS_estimator, estimate_sups_sigma, tune_km_grid
    from unbiased_mcmc.SUPS import neyman_allocation

    rng = np.random.default_rng(rng)
    budgets = np.unique(np.atleast_1d(M))
    rows = []
    tuning_by_index = {}
    for index in tqdm(sorted(set(indices)), desc="SUPS LOO", unit="index"):
        tuning = tune_km_grid(
            X, y, [index], lambda_grid, nrep=n_tune, rng=rng,
        )
        k_grid, m_grid = tuning["k_grid"], tuning["m_grid"]
        tuning_by_index[index] = (k_grid, m_grid)
        sigma, pilot_cost = estimate_sups_sigma(
            X, y, [index], lambda_grid, k_grid, m_grid, N_pilot=N_pilot, rng=rng,
        )
        for total_budget in budgets:
            budget = neyman_allocation(lambda_grid, sigma, total_budget)
            for rep in range(nrep):
                integral, production_cost = SUPS_estimator(
                    X, y, [index], lambda_grid, budget, k_grid, m_grid, rng=rng,
                )
                # Record the shared pilot cost once for this index.
                rows.append((
                    index, total_budget, rep, integral - np.log(2.0),
                    pilot_cost, production_cost,
                ))
                pilot_cost = 0

    scores = pd.DataFrame(
        rows, columns=["index", "M", "rep", "log_score", "pilot_cost", "production_cost"],
    )
    return scores, tuning_by_index


def plot_sups_loo_log_score_boxplots(scores, reference):
    """Plot estimated minus reference LOO log scores by index and budget."""
    reference = np.asarray(reference, dtype=float)

    def scientific_labels(values):
        labels = []
        for value in values:
            if value == 0:
                labels.append("0")
            else:
                coefficient, exponent = f"{value:.2e}".split("e")
                labels.append(rf"${float(coefficient):g}\times 10^{{{int(exponent)}}}$")
        return labels

    plots = {}
    for M, budget_scores in scores.groupby("M", observed=True):
        plot_data = budget_scores.copy()
        plot_data["error"] = plot_data["log_score"] - reference[plot_data["index"].to_numpy(dtype=int)]
        plot_data["index"] = pd.Categorical(plot_data["index"], ordered=True)
        plots[M] = (
            p9.ggplot(plot_data, p9.aes(x="index", y="error"))
            + p9.geom_hline(yintercept=0, linetype="dashed", color="black", size=0.5)
            + p9.geom_boxplot(width=0.6, fill="white", color="black", size=0.5)
            + p9.scale_y_continuous(labels=scientific_labels)
            + p9.labs(x="Index", y="")
            + _meeting_plot_theme()
            + p9.theme(
                figure_size=(12, 6),
                axis_text=p9.element_text(size=40),
                axis_title=p9.element_text(size=40),
            )
        )
    return plots
