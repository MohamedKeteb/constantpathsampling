"""Compare pointwise SUPS and Mixture IS at matched Gibbs update counts."""

import numpy as np
import pandas as pd
import plotnine as p9
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
from tqdm.auto import tqdm

from experiments.bayesian_cv import _plot_sups_loo_mse, compute_sups_pointwise_loo_mse
from experiments.mix_pgg import compute_mix_pgg_loo_log_scores


_MIXTURE_BLUE = "#0072B2"


class _HatchedMixtureBoxplot(p9.geom_boxplot):
    @staticmethod
    def draw_group(data, panel_params, coord, ax, **params):
        start = len(ax.collections)
        p9.geom_boxplot.draw_group(data, panel_params, coord, ax, **params)
        if data["fill"].iloc[0] == _MIXTURE_BLUE:
            for artist in ax.collections[start:]:
                if isinstance(artist, PolyCollection):
                    artist.set_facecolor("white")
                    artist.set_edgecolor(_MIXTURE_BLUE)
                    artist.set_hatch("///")

    @staticmethod
    def draw_legend(data, da, layer):
        start = len(da.get_children())
        p9.geom_boxplot.draw_legend(data, da, layer)
        if data["fill"] == _MIXTURE_BLUE:
            for artist in da.get_children()[start:]:
                if isinstance(artist, Rectangle):
                    artist.set_facecolor("white")
                    artist.set_edgecolor(_MIXTURE_BLUE)
                    artist.set_hatch("///")
        return da


def compute_sups_mix_loo_mse(
    X, y, lambda_grid, M_grid, indices=(1, 15, 28), nrep=100, *,
    N_pilot=100, n_tune=100, reference=None, rng=None, return_runs=False,
):
    """Return the MSE summary and, if requested, the individual log scores."""
    rng = np.random.default_rng(rng)
    sups_summary, sups_runs, _ = compute_sups_pointwise_loo_mse(
        X, y, lambda_grid, M_grid, indices, nrep=nrep,
        N_pilot=N_pilot, n_tune=n_tune, reference=reference, rng=rng,
    )
    rows = []
    mixture_runs = []
    for row in tqdm(sups_summary.itertuples(index=False), total=len(sups_summary),
                    desc="Mixture IS", unit="budget"):
        mixture_cost = int(round(row.mean_cost))
        errors = np.empty(nrep)
        for rep in range(nrep):
            scores = compute_mix_pgg_loo_log_scores(X, y, M=mixture_cost, rng=rng)
            log_score = scores[row.index]
            errors[rep] = log_score - row.reference_score
            if return_runs:
                mixture_runs.append((
                    row.index, row.M, rep, log_score, row.reference_score, mixture_cost,
                ))
        rows.append((row.index, row.M, np.mean(errors**2), mixture_cost, row.reference_score))

    mixture_summary = pd.DataFrame(rows, columns=sups_summary.columns)
    summary = pd.concat(
        [sups_summary.assign(method="SUPS"), mixture_summary.assign(method="Mixture IS")],
        ignore_index=True,
    )
    if not return_runs:
        return summary

    columns = ["index", "M", "rep", "log_score", "reference_score", "production_cost"]
    runs = pd.concat([
        sups_runs[columns].assign(method="SUPS"),
        pd.DataFrame(mixture_runs, columns=columns).assign(method="Mixture IS"),
    ], ignore_index=True)
    return summary, runs


def plot_sups_mix_loo_mse(summary):
    """Return one log-log comparison plot per selected index."""
    return {
        index: _plot_sups_loo_mse(data, method_column="method")
        for index, data in summary.groupby("index")
    }


def plot_sups_mix_loo_boxplots(runs):
    """Compare pointwise log-LOO errors with side-by-side boxes for each index."""
    plot = _plot_loo_error_boxplots(
        runs.assign(error=runs["log_score"] - runs["reference_score"]),
        methods=("SUPS", "Mixture IS"),
    )
    if runs["M"].nunique() > 1:
        plot += p9.facet_wrap("~M", labeller="label_both")
    return plot


def _plot_loo_error_boxplots(runs, methods, *, labels=True):
    plot_data = runs.assign(
        index=pd.Categorical(runs["index"], ordered=True),
        method=pd.Categorical(runs["method"], categories=methods),
    )
    return (
        p9.ggplot(plot_data, p9.aes(x="index", y="error", fill="method"))
        + p9.geom_hline(yintercept=0, linetype="dashed", size=0.5)
        + _HatchedMixtureBoxplot(width=0.7, position="dodge", color="black", size=0.5)
        + p9.scale_fill_manual(values=dict(zip(methods, ("white", _MIXTURE_BLUE))), labels=labels)
        + p9.labs(x="Index", y="")
        + p9.theme_classic(base_size=15)
        + p9.theme(
            figure_size=(12, 6),
            axis_text=p9.element_text(size=40),
            axis_title=p9.element_text(size=40),
            legend_position="inside",
            legend_position_inside=(0.98, 0.98),
            legend_justification_inside=(1, 1),
            legend_title=p9.element_blank(),
            legend_text=p9.element_text(size=25),
        )
    )
