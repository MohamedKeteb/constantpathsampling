"""Mixture importance sampling for logistic leave-one-out scores."""

import numpy as np
from scipy.special import logsumexp, softmax

from experiments.bayesian_cv import make_pgg_laplace_step


def sample_mix_pgg(X, y, M, *, rng=None):
    """Run M Pólya–Gamma–Laplace updates targeting the LOO mixture."""
    X = np.asarray(X, dtype=float)
    signed_X = (1 - 2 * np.asarray(y, dtype=float))[:, None] * X
    rng = np.random.default_rng(rng)
    steps = [
        make_pgg_laplace_step(X, y, lam=0.0, hold_out=[index])
        for index in range(len(X))
    ]

    beta = np.zeros(X.shape[1])
    draws = np.empty((M, X.shape[1]))
    for iteration in range(M):
        # Conditional probabilities for the excluded index are proportional to 1 / L_i.
        index_probs = softmax(np.logaddexp(0.0, signed_X @ beta))
        index = rng.choice(len(X), p=index_probs)
        beta = steps[index](beta, rng)
        draws[iteration] = beta
    return draws


def compute_mix_pgg_loo_log_scores(X, y, M, *, rng=None):
    """Return one log-LOO score per observation using the second half of a chain."""
    draws = sample_mix_pgg(X, y, M, rng=rng)[M // 2:]
    return mix_loo_log_scores_from_draws(X, y, draws)


def mix_loo_log_scores_from_draws(X, y, draws):
    """Evaluate the same mixture IS estimator for draws from any sampler."""
    signed_X = (1 - 2 * np.asarray(y, dtype=float))[:, None] * np.asarray(X, dtype=float)
    # Contract over the few coefficients directly, without calling BLAS matmul.
    signed_logits = np.einsum("sp,ip->si", draws, signed_X)
    if not np.isfinite(signed_logits).all():
        raise FloatingPointError("Non-finite Mixture IS logits in the retained Gibbs draws.")
    log_lik = -np.logaddexp(0.0, signed_logits)
    log_normalizer = logsumexp(-log_lik, axis=1, keepdims=True)
    log_weights = -log_lik - log_normalizer

    # log(w_i * L_i) = -log_normalizer for every index i.
    return logsumexp(-log_normalizer) - logsumexp(log_weights, axis=0)
