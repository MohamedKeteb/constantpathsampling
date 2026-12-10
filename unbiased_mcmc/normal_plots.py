import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from statistics import NormalDist

import numpy as np
import pandas as pd
import plotnine as p9
from tqdm.auto import tqdm

from unbiased_mcmc.IS import IS_estimator
from unbiased_mcmc.SUPS import SUPS_estimator, neyman_allocation, estimate_sigma
from unbiased_mcmc.UPS import E_lambda
from unbiased_mcmc.UPS import UPS_estimator
from unbiased_mcmc.tune_umcmc import tune_km_grid, estimate_moments


def compare_estimators(
	lambda_grid,
	m2,
	sigma,
	k_grid,
	m_grid,
	lag,
	mean_init,
	Sigma_init,
	Sigma,
	cholesky_Sigma,
	inv_cholesky_Sigma,
	log_target_path,
	grad_log_target_path,
	log_target0,
	log_target1,
	D,
	d,
	M=100,
	nrep=500,
	true_value=0.0,
	n_workers=14,
):
	

	max_workers = min(os.cpu_count() or 1, n_workers, 2 * nrep)
	budget = neyman_allocation(lambda_grid, sigma, M)

	def run_ups(_):
		estimate, cost = UPS_estimator(
			lambda_grid,
			m2,
			k_grid,
			m_grid,
			lag,
			mean_init,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			grad_log_target_path,
			M,
		)
		return float(np.asarray(estimate)), float(np.asarray(cost))

	def run_sups(_):
		estimate, cost = SUPS_estimator(
			lambda_grid,
			budget,
			k_grid,
			m_grid,
			lag,
			mean_init,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			grad_log_target_path,
		)
		return float(np.asarray(estimate)), float(np.asarray(cost))

	ups_results = [None] * nrep
	sups_results = [None] * nrep
	with ThreadPoolExecutor(max_workers=max_workers) as executor:
		future_methods = {}
		for index in range(nrep):
			future_methods[executor.submit(run_ups, index)] = ("UPS", index)
			future_methods[executor.submit(run_sups, index)] = ("SUPS", index)

		with tqdm(total=nrep, desc="UPS", position=0) as ups_progress, tqdm(
			total=nrep, desc="SUPS", position=1
		) as sups_progress:
			for future in as_completed(future_methods):
				method, index = future_methods[future]
				result = future.result()
				if method == "UPS":
					ups_results[index] = result
					ups_progress.update(1)
				else:
					sups_results[index] = result
					sups_progress.update(1)

	ups_values = np.asarray([result[0] for result in ups_results])
	ups_costs = np.asarray([result[1] for result in ups_results])
	sups_values = np.asarray([result[0] for result in sups_results])
	sups_costs = np.asarray([result[1] for result in sups_results])

	M_is = max(1, int(round((ups_costs.mean() + sups_costs.mean()) / 2)))
	log_weight = lambda x: log_target1(x, D) - log_target0(x)
	proposal = lambda: np.random.normal(size=d)
	batch_log_weight = lambda samples: log_target1(samples, D) - log_target0(samples)
	batch_proposal = lambda sample_count: np.random.normal(size=(sample_count, d))
	is_values = [None] * nrep
	with ThreadPoolExecutor(max_workers=max_workers) as executor:
		is_futures = {
			executor.submit(
				IS_estimator,
				log_weight,
				proposal,
				M_is,
				batch_log_weight=batch_log_weight,
				batch_proposal=batch_proposal,
			): index
			for index in range(nrep)
		}
		for future in tqdm(
			as_completed(is_futures), total=nrep, desc="IS replications"
		):
			is_values[is_futures[future]] = future.result()
	is_values = np.asarray(is_values)

	comparison_mse = {
		"UPS": np.mean((ups_values - true_value) ** 2),
		"SUPS": np.mean((sups_values - true_value) ** 2),
		"IS": np.mean((is_values - true_value) ** 2),
	}
	results = {
		"UPS_values": ups_values,
		"UPS_costs": ups_costs,
		"SUPS_values": sups_values,
		"SUPS_costs": sups_costs,
		"IS_values": is_values,
		"M_is": M_is,
		"MSE": comparison_mse,
		"budget": budget,
		"n_workers": max_workers,
	}

	plot_data = pd.DataFrame(
		{
			"Estimate": np.concatenate([ups_values, sups_values, is_values]),
			"Estimator": np.repeat(["UPS", "SUPS", "IS"], nrep),
		}
	)
	plot_data["Estimator"] = pd.Categorical(
		plot_data["Estimator"],
		categories=["UPS", "SUPS", "IS"],
		ordered=True,
	)
	comparison_plot = (
		p9.ggplot(plot_data, p9.aes(x="Estimator", y="Estimate"))
		+ p9.geom_boxplot(width=0.6, fill="white", color="black", size=0.5)
		+ p9.geom_hline(
			yintercept=true_value,
			linetype="dashed",
			color="black",
			size=0.5,
		)
		+ p9.labs(x="", y="", title=None)
		+ p9.theme_classic(base_size=15)
		+ p9.theme(
			figure_size=(12, 6),
			axis_text=p9.element_text(size=40),
			axis_title=p9.element_text(size=40),
		)
	)
	results["plot"] = comparison_plot

	print(
		f"Workers={max_workers} | M_IS={M_is} | "
		f"coût moyen UPS={ups_costs.mean():.1f} | "
		f"coût moyen SUPS={sups_costs.mean():.1f}"
	)
	print("MSE:", comparison_mse)
	return results


def compare_estimators_mse_by_budget(
	lambda_grid,
	m2,
	sigma,
	k_grid,
	m_grid,
	lag,
	mean_init,
	Sigma_init,
	Sigma,
	cholesky_Sigma,
	inv_cholesky_Sigma,
	log_target_path,
	grad_log_target_path,
	log_target0,
	log_target1,
	D,
	d,
	M_values,
	nrep,
	true_value=0.0,
	n_workers=14,
	make_plots=True,
):
	

	max_workers = min(os.cpu_count() or 1, n_workers, 2 * nrep)
	records = []
	replicates = {}
	budget_results = {}

	for M in M_values:
		budget = neyman_allocation(lambda_grid, sigma, M)

		def run_ups(_):
			estimate, cost = UPS_estimator(
				lambda_grid,
				m2,
				k_grid,
				m_grid,
				lag,
				mean_init,
				Sigma_init,
				Sigma,
				cholesky_Sigma,
				inv_cholesky_Sigma,
				log_target_path,
				grad_log_target_path,
				M,
			)
			return float(np.asarray(estimate)), float(np.asarray(cost))

		def run_sups(_):
			estimate, cost = SUPS_estimator(
				lambda_grid,
				budget,
				k_grid,
				m_grid,
				lag,
				mean_init,
				Sigma_init,
				Sigma,
				cholesky_Sigma,
				inv_cholesky_Sigma,
				log_target_path,
				grad_log_target_path,
			)
			return float(np.asarray(estimate)), float(np.asarray(cost))

		method_runs = {"UPS": run_ups, "SUPS": run_sups}
		method_results = {method: [None] * nrep for method in method_runs}
		with ThreadPoolExecutor(max_workers=max_workers) as executor:
			future_methods = {
				executor.submit(run, index): (method, index)
				for method, run in method_runs.items()
				for index in range(nrep)
			}
			for future in tqdm(
				as_completed(future_methods),
				total=len(future_methods),
				desc=f"M={M} UPS/SUPS",
			):
				method, index = future_methods[future]
				method_results[method][index] = future.result()

		ups_values = np.asarray([result[0] for result in method_results["UPS"]])
		ups_costs = np.asarray([result[1] for result in method_results["UPS"]])
		sups_values = np.asarray([result[0] for result in method_results["SUPS"]])
		sups_costs = np.asarray([result[1] for result in method_results["SUPS"]])
		M_is = max(1, int(round((ups_costs.mean() + sups_costs.mean()) / 2)))
		budget_results[int(M)] = {
			"UPS": (ups_values, float(ups_costs.mean())),
			"SUPS": (sups_values, float(sups_costs.mean())),
			"M_is": M_is,
		}

	M_is_by_budget = {
		budget: result["M_is"] for budget, result in budget_results.items()
	}
	max_M_is = max(M_is_by_budget.values())
	batch_log_weight = lambda samples: log_target1(samples, D) - log_target0(samples)
	batch_proposal = lambda sample_count: np.random.normal(size=(sample_count, d))

	def run_is_replication(_):
		samples = batch_proposal(max_M_is)
		log_weights = np.asarray(batch_log_weight(samples), dtype=float)
		if log_weights.shape != (max_M_is,):
			raise ValueError("batch log weight must return one value per IS sample")
		cumulative_log_sums = np.logaddexp.accumulate(log_weights)
		return {
			budget: float(cumulative_log_sums[M_is - 1] - np.log(M_is))
			for budget, M_is in M_is_by_budget.items()
		}

	is_replications = [None] * nrep
	with ThreadPoolExecutor(max_workers=max_workers) as executor:
		is_futures = {
			executor.submit(run_is_replication, index): index
			for index in range(nrep)
		}
		for future in tqdm(
			as_completed(is_futures),
			total=nrep,
			desc=f"IS prefixes (max M={max_M_is})",
		):
			is_replications[is_futures[future]] = future.result()

	for M in M_values:
		budget = int(M)
		M_is = M_is_by_budget[budget]
		is_values = np.asarray(
			[replication[budget] for replication in is_replications], dtype=float
		)
		method_values = {
			method: result
			for method, result in budget_results[budget].items()
			if method != "M_is"
		}
		method_values["IS"] = (is_values, float(M_is))
		replicates[budget] = {
			method: values.copy() for method, (values, _) in method_values.items()
		}
		for method, (values, mean_cost) in method_values.items():
			bias_squared = float((np.mean(values) - true_value) ** 2)
			variance = float(np.var(values))
			records.append(
				{
					"M": budget,
					"Estimator": method,
					"Cost": float(mean_cost),
					"Bias squared": bias_squared,
					"Variance": variance,
					"MSE": bias_squared + variance,
					"M_is": M_is,
				}
			)

	results_data = pd.DataFrame(records)
	plots = {}
	for metric in (("Bias squared", "Variance", "MSE") if make_plots else ()):
		metric_data = results_data.loc[
			(results_data["Cost"] > 0) & (results_data[metric] > 0)
		].copy()
		min_exponent = int(np.floor(np.log10(metric_data["Cost"].min())))
		max_exponent = int(np.ceil(np.log10(metric_data["Cost"].max())))
		if min_exponent == max_exponent:
			max_exponent += 1
		cost_breaks = np.power(10.0, np.arange(min_exponent, max_exponent + 1))
		curve_labels = {"UPS": "UPS", "SUPS": "SUPS", "IS": "IS"}
		if metric == "MSE":
			for estimator, estimator_data in metric_data.groupby("Estimator"):
				if estimator_data["Cost"].nunique() >= 2:
					slope = np.polyfit(
						np.log10(estimator_data["Cost"]),
						np.log10(estimator_data[metric]),
						1,
					)[0]
					curve_labels[estimator] = f"{estimator} (slope={slope:.2f})"
		plot = (
			p9.ggplot(
				metric_data,
				p9.aes(x="Cost", y=metric, group="Estimator"),
			)
			+ p9.geom_line(color="black", size=1.2)
			+ p9.geom_point(shape="o", color="black", size=2)
			+ p9.scale_x_log10(
				breaks=cost_breaks,
				minor_breaks=[],
				expand=(0.05, 0, 0.55, 0),
			)
			+ p9.scale_y_log10()
			+ p9.labs(
				x="Average cost",
				y="",
			)
			+ p9.theme_classic(base_size=15)
			+ p9.theme(
				figure_size=(12, 6),
				axis_text=p9.element_text(size=40),
				axis_title=p9.element_text(size=40),
			)
		)
		plot = _label_estimator_curves(
			plot, metric_data, "Cost", metric, curve_labels,
			lambda cost: cost * 10**0.07, log_y=True,
		)
		plots[metric] = plot
	return {"data": results_data, "replicates": replicates, "plots": plots}


def _label_estimator_curves(
	plot, metric_data, x, metric, curve_labels, label_x, log_y=False, label_size=20,
):
	if metric_data.empty:
		return plot
	curve_ends = (
		metric_data.sort_values(x).groupby("Estimator", observed=True).tail(1)
		.sort_values(metric).copy()
	)
	curve_ends["curve_label"] = curve_ends["Estimator"].map(curve_labels)
	values = metric_data[metric].to_numpy()
	minimum_gap = 0.08 * (np.ptp(np.log10(values) if log_y else values) or 1.0)
	ends = curve_ends[metric].to_numpy(dtype=float)
	positions = np.log10(ends) if log_y else ends
	# Enforce spacing in the coordinates used to display the labels.
	label_positions = positions.copy()
	for index in range(1, len(label_positions)):
		label_positions[index] = max(label_positions[index], label_positions[index - 1] + minimum_gap)
	moved = label_positions > positions
	curve_ends["label_y"] = np.power(10.0, label_positions) if log_y else label_positions
	curve_ends["label_x"] = label_x(curve_ends[x])
	if moved.any():
		plot += p9.geom_segment(
			data=curve_ends.loc[moved],
			mapping=p9.aes(x=x, y=metric, xend="label_x", yend="label_y"),
			inherit_aes=False,
			color="black",
			size=0.35,
		)
	plot += p9.geom_text(
		data=curve_ends,
		mapping=p9.aes(x="label_x", y="label_y", label="curve_label"),
		ha="left",
		size=label_size,
	)
	return plot


def compare_estimators_table(
	lambda_grid,
	m2,
	sigma,
	k_grid,
	m_grid,
	lag,
	mean_init,
	Sigma_init,
	Sigma,
	cholesky_Sigma,
	inv_cholesky_Sigma,
	log_target_path,
	grad_log_target_path,
	log_target0,
	log_target1,
	D,
	d=2,
	M=50,
	nrep=100,
	true_value=0.0,
	n_workers=14,
	scientific=True,
):
	"""Return one row per estimator for the Gaussian comparison table.

	UPS and SUPS use normal-approximation intervals for the mean over replications.
	For IS, apply the delta method to the mean of the independent ratio
	estimates before taking its log. The error metrics still use the
	individual log-ratio estimates at budget M_is.
	Set ``scientific=False`` to return raw numeric values and interval tuples.
	"""
	if nrep < 2:
		raise ValueError("nrep must be at least 2 to compute confidence intervals")

	comparison = compare_estimators_mse_by_budget(
		lambda_grid,
		m2,
		sigma,
		k_grid,
		m_grid,
		lag,
		mean_init,
		Sigma_init,
		Sigma,
		cholesky_Sigma,
		inv_cholesky_Sigma,
		log_target_path,
		grad_log_target_path,
		log_target0,
		log_target1,
		D,
		d,
		M_values=(M,),
		nrep=nrep,
		true_value=true_value,
		n_workers=n_workers,
		make_plots=False,
	)
	table = comparison["data"].set_index("Estimator")
	replicates = comparison["replicates"][M]
	critical_value = NormalDist().inv_cdf(0.975)
	intervals = {}
	for method in ("UPS", "SUPS"):
		values = replicates[method]
		center = values.mean()
		radius = critical_value * values.std(ddof=1) / np.sqrt(nrep)
		intervals[method] = (center - radius, center + radius)

	log_ratios = replicates["IS"]
	log_scale = log_ratios.max()
	ratios = np.exp(log_ratios - log_scale)
	mean_ratio = ratios.mean()
	center = log_scale + np.log(mean_ratio)
	radius = critical_value * ratios.std(ddof=1) / (np.sqrt(nrep) * mean_ratio)
	intervals["IS"] = (center - radius, center + radius)

	table["95% CI"] = pd.Series(intervals)
	table["MSE × Cost"] = table["MSE"] * table["Cost"]
	ups_inefficiency = table.at["UPS", "MSE × Cost"]
	table["Efficiency gain (%)"] = np.nan
	if ups_inefficiency > 0:
		table["Efficiency gain (%)"] = 100 * (1 - table["MSE × Cost"] / ups_inefficiency)
	table.at["UPS", "Efficiency gain (%)"] = 0.0
	table = table[
		[
			"Bias squared",
			"Variance",
			"MSE",
			"95% CI",
			"MSE × Cost",
			"Efficiency gain (%)",
			"Cost",
			"M_is",
		]
	]
	if scientific:
		for column in table.columns.drop("95% CI"):
			table[column] = table[column].map("{:.3e}".format)
		table["95% CI"] = table["95% CI"].map(
			lambda bounds: "[{:.3e}, {:.3e}]".format(*bounds)
		)
	return table


def plot_mse_by_alpha(
	lambda_grid,
	Sigma,
	mean_init,
	Sigma_init,
	cholesky_Sigma,
	inv_cholesky_Sigma,
	log_target0,
	log_target1,
	alpha_values=(0.5, 1, 2, 3),
	M=100,
	nrep=50,
	n_tune=100,
	n_moments=100,
	n_pilot=100,
	n_workers=14,
):
	"""Compare UPS, SUPS and IS MSE across mean shifts in dimension two."""
	d = 2
	rows = []
	alpha_results = {}

	for alpha in alpha_values:
		D = alpha * np.ones(d)
		log_target_path = lambda x, path, D=D: (
			(1 - path) * log_target0(x) + path * log_target1(x, D)
		)
		grad_log_target_path = lambda x, path, D=D: (
			log_target1(x, D) - log_target0(x)
		)
		km = tune_km_grid(
			lambda_grid,
			mean_init,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			lag=1,
			nrep=n_tune,
		)
		k_grid = km["k_grid"]
		m_grid = km["m_grid"]
		lag = k_grid
		moment_results = estimate_moments(
			lambda_grid,
			k_grid,
			m_grid,
			mean_init,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			grad_log_target_path,
			lag=lag,
			nrep=n_moments,
		)
		sigma = estimate_sigma(
			lambda_grid,
			k_grid,
			m_grid,
			lag,
			mean_init,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			grad_log_target_path,
			N_pilot=n_pilot,
		)
		comparison = compare_estimators_mse_by_budget(
			lambda_grid,
			moment_results["m2"],
			sigma,
			k_grid,
			m_grid,
			lag,
			mean_init,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			grad_log_target_path,
			log_target0,
			log_target1,
			D,
			d,
			M_values=(M,),
			nrep=nrep,
			true_value=0.0,
			n_workers=n_workers,
			make_plots=False,
		)
		data = comparison["data"].copy()
		data["alpha"] = alpha
		rows.append(data)
		alpha_results[alpha] = comparison

	results_data = pd.concat(rows, ignore_index=True)
	plot = (
		p9.ggplot(
			results_data,
			p9.aes(x="alpha", y="MSE", group="Estimator"),
		)
		+ p9.geom_line(color="black", size=1.2)
		+ p9.geom_point(shape="o", color="black", size=2)
		+ p9.scale_x_continuous(breaks=list(alpha_values), expand=(0.05, 0, 0.55, 0))
		+ p9.scale_y_log10(minor_breaks=[])
		+ p9.labs(x=r"$\alpha$", y="")
		+ p9.theme_classic(base_size=15)
		+ p9.theme(
			figure_size=(12, 6),
			axis_text=p9.element_text(size=40),
			axis_title=p9.element_text(size=40),
		)
	)
	plot = _label_estimator_curves(
		plot, results_data.loc[results_data["MSE"] > 0], "alpha", "MSE",
		{"UPS": "UPS", "SUPS": "SUPS", "IS": "IS"},
		lambda alpha: alpha + 0.02 * (np.ptp(alpha_values) or 1.0),
		log_y=True,
	)
	return {"data": results_data, "plot": plot, "by_alpha": alpha_results}


def compare_estimators_mse_by_dimension(
	lambda_grid,
	log_target0,
	log_target1,
	dimensions,
	M_by_dimension,
	alpha=3.0,
	nrep=50,
	lag=1,
	init_mean=-2.0,
	init_variance=1.0,
	n_tune=100,
	n_pilot=100,
	n_moments=100,
	n_workers=14,
):
	"""Simulate UPS, SUPS, and IS error metrics by dimension for Gaussian shifts.

	The mean shift is ``alpha * ones(d)``. Each dimension uses its corresponding
	budget from ``M_by_dimension``. The IS sample count is set by the average
	UPS/SUPS cost over ``nrep`` replications at that dimension and budget.
	"""

	rows = []
	dimension_results = {}
	for dimension in dimensions:
		d = int(dimension)
		M = int(M_by_dimension[d])
		D = alpha * np.ones(d)
		Sigma = np.eye(d)
		Sigma_init = init_variance * np.eye(d)
		mean_init_d = init_mean * np.ones(d)
		cholesky_Sigma = np.linalg.cholesky(Sigma)
		inv_cholesky_Sigma = np.linalg.inv(cholesky_Sigma)
		log_target_path = lambda x, path, D=D: (
			(1 - path) * log_target0(x) + path * log_target1(x, D)
		)
		grad_log_target_path = lambda x, path, D=D: (
			log_target1(x, D) - log_target0(x)
		)
		km = tune_km_grid(
			lambda_grid,
			mean_init_d,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			lag=lag,
			nrep=n_tune,
		)
		k_grid = km["k_grid"]
		m_grid = km["m_grid"]
		moments = estimate_moments(
			lambda_grid,
			k_grid,
			m_grid,
			mean_init_d,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			grad_log_target_path,
			lag=lag,
			nrep=n_moments,
		)
		sigma = estimate_sigma(
			lambda_grid,
			k_grid,
			m_grid,
			lag,
			mean_init_d,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			grad_log_target_path,
			N_pilot=n_pilot,
		)
		comparison = compare_estimators_mse_by_budget(
			lambda_grid,
			moments["m2"],
			sigma,
			k_grid,
			m_grid,
			lag,
			mean_init_d,
			Sigma_init,
			Sigma,
			cholesky_Sigma,
			inv_cholesky_Sigma,
			log_target_path,
			grad_log_target_path,
			log_target0,
			log_target1,
			D,
			d,
			M_values=(M,),
			nrep=nrep,
			true_value=0.0,
			n_workers=n_workers,
			make_plots=False,
		)
		data = comparison["data"].copy()
		data["Dimension"] = d
		rows.append(data)
		dimension_results[d] = comparison

	results_data = pd.concat(rows, ignore_index=True)
	results_data["Estimator"] = pd.Categorical(
		results_data["Estimator"],
		categories=["UPS", "SUPS", "IS"],
		ordered=True,
	)
	return {"data": results_data, "by_dimension": dimension_results}


def plot_estimators_mse_by_dimension(results, budget_schedule=None):
	"""Plot dimension comparison metrics, labeling the x-axis for power budgets."""
	results_data = results["data"]
	dimensions = sorted(results_data["Dimension"].unique())
	plots = {}
	for metric in ("Bias squared", "Variance", "MSE"):
		metric_data = results_data.loc[results_data[metric] > 0]
		plot = (
			p9.ggplot(
				metric_data,
				p9.aes(
					x="Dimension",
					y=metric,
					group="Estimator",
				),
			)
			+ p9.geom_line(color="black", size=1.2)
			+ p9.geom_point(shape="o", color="black", size=2)
			+ p9.scale_x_continuous(breaks=list(dimensions), expand=(0.05, 0, 0.55, 0))
			+ p9.scale_y_log10()
			+ p9.labs(x="Dimension" if budget_schedule == "power" else "", y="")
			+ p9.theme_classic(base_size=15)
			+ p9.theme(
				figure_size=(12, 6),
				axis_text=p9.element_text(size=40),
				axis_title_x=p9.element_text(size=40),
			)
		)
		if budget_schedule != "power":
			plot += p9.theme(axis_text_x=p9.element_blank())
		plots[metric] = _label_estimator_curves(
			plot, metric_data, "Dimension", metric,
			{"UPS": "UPS", "SUPS": "SUPS", "IS": "IS"},
			lambda dimension: dimension + 0.02 * (np.ptp(dimensions) or 1.0),
			log_y=True,
			label_size=25,
		)
	return plots


def plot_E_lambda_over_q(
	lambda_grid,
	m2,
	k_grid,
	m_grid,
	lag,
	mean_init,
	Sigma_init,
	Sigma,
	cholesky_Sigma,
	inv_cholesky_Sigma,
	log_target_path,
	grad_log_target_path,
	nrep=10,
):
	lambda_grid = np.asarray(lambda_grid, dtype=float)
	m2 = np.asarray(m2, dtype=float)

	widths = np.diff(lambda_grid)
	heights = 0.5 * (
		 np.sqrt(np.maximum(m2[:-1], 0.0))
		+ np.sqrt(np.maximum(m2[1:], 0.0))
	)
	weights = widths * heights
	normalizer = np.sum(weights)
	if not np.isfinite(normalizer) or normalizer <= 0:
		raise ValueError("m2 must define a finite, nonzero proposal density")
	interval_densities = heights / normalizer
	interval_indices = np.clip(
		np.searchsorted(lambda_grid, lambda_grid, side="right") - 1,
		0,
		widths.size - 1,
	)
	q_values = interval_densities[interval_indices]

	mean_estimates = []
	for lam in lambda_grid:
		replicates = np.asarray(
			[
				E_lambda(
					lam,
					lambda_grid,
					k_grid,
				m_grid,
				lag,
				mean_init,
				Sigma_init,
				Sigma,
				cholesky_Sigma,
				inv_cholesky_Sigma,
				log_target_path,
				grad_log_target_path,
				)[0]
				for _ in range(nrep)
			]
		)
		mean_estimates.append(np.mean(replicates, axis=0))

	estimates = np.asarray(mean_estimates)
	if estimates.ndim == 1:
		values = estimates / q_values
		data = pd.DataFrame(
			{"lambda": lambda_grid, "estimate": values}
		)
		plot = p9.ggplot(data, p9.aes(x="lambda", y="estimate"))
	else:
		components = estimates.reshape(estimates.shape[0], -1)
		values = components / q_values[:, None]
		data = pd.DataFrame(
			{
				"lambda": np.tile(lambda_grid, components.shape[1]),
				"estimate": values.T.reshape(-1),
				"component": np.repeat(
					[np.arange(components.shape[1]) + 1], lambda_grid.size, axis=0
				).T.reshape(-1),
			}
		)
		plot = p9.ggplot(
			data,
			p9.aes(x="lambda", y="estimate", group="component"),
		)
		plot += p9.facet_wrap("~component", ncol=1, scales="free_y")

	return (
		plot
		+ p9.geom_line(color="black", size=0.6)
		+ p9.geom_point(color="black", fill="white", size=1.5)
		+ p9.labs(x=r"$\lambda$", y="", title=None)
		+ p9.theme_classic(base_size=15)
		+ p9.theme(
			figure_size=(12, 6),
			axis_text=p9.element_text(size=40),
			axis_title=p9.element_text(size=40),
			strip_text=p9.element_text(size=40),
			panel_background=p9.element_rect(fill="white", color="white"),
			plot_background=p9.element_rect(fill="white", color="white"),
		)
	)
