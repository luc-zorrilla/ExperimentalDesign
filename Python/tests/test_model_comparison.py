#!/usr/bin/env python3
"""Tests for marginal likelihoods and Bayesian model comparison.

These checks cover:

* exact marginal likelihoods for the linear 1D and spherical models against an
  independent scalar closed-form calculation;
* agreement of the Laplace approximation with the exact marginal likelihood for
  those linear models;
* agreement of the density-model Laplace marginal likelihood with a
  Gauss-Hermite quadrature reference;
* synthetic model recovery for all three candidate models;
* the requirement that model comparison uses a common observation design and
  dataset.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from live_gui.pipeline import (  # noqa: E402
    make_problem,
    optimize_problem,
    exact_log_marginal_likelihood,
    laplace_log_marginal_likelihood,
    make_comparison_problems,
    compare_models,
)


def scalar_exact_log_marginal_likelihood(problem, prior_mean, prior_std):
    """Independent closed-form marginal likelihood for a scalar linear model."""
    j = np.asarray(problem.observe(problem.solve(np.array([1.0]))), dtype=float)
    y = np.asarray(problem.noisy_data, dtype=float)
    prior_mean = float(np.asarray(prior_mean, dtype=float).reshape(-1)[0])
    prior_std = float(np.asarray(prior_std, dtype=float).reshape(-1)[0])
    sigma_n = float(problem.noise_sigma)
    n = len(y)

    jTj = float(j @ j)
    residual = y - prior_mean * j
    denom = 1.0 + (prior_std**2 / sigma_n**2) * jTj
    quad = (
        float(residual @ residual) / sigma_n**2
        - (prior_std**2 / sigma_n**4)
        * float(j @ residual) ** 2
        / denom
    )
    logdet = (n - 1) * np.log(sigma_n**2) + np.log(
        sigma_n**2 + prior_std**2 * jTj
    )
    return -0.5 * n * np.log(2.0 * np.pi) - 0.5 * logdet - 0.5 * quad


def gauss_hermite_log_marginal_likelihood(state, n_nodes=16):
    """Gauss-Hermite reference around the Laplace posterior."""
    problem = state["problem"]
    params_map = np.asarray(state["params_map"], dtype=float)
    hessian = np.asarray(state["hessian"], dtype=float)
    d = len(params_map)
    cov = np.linalg.inv(0.5 * (hessian + hessian.T))
    cholesky = np.linalg.cholesky(cov)
    prior_mean = np.asarray(state["prior_mean"], dtype=float)
    prior_std = np.asarray(state["prior_std"], dtype=float)

    nodes, weights = np.polynomial.hermite.hermgauss(n_nodes)
    z1d = np.sqrt(2.0) * nodes
    logw1d = np.log(weights) - 0.5 * np.log(np.pi)

    grids = np.meshgrid(*([z1d] * d), indexing="ij")
    zs = np.stack([g.ravel() for g in grids], axis=1)
    logws = np.zeros(len(zs))
    for k in range(d):
        wgrid = np.meshgrid(*([logw1d] * d), indexing="ij")
        logws = logws + np.asarray(wgrid[k]).ravel()

    sign, logdet_cov = np.linalg.slogdet(cov)
    assert sign > 0
    logq = (
        -0.5 * d * np.log(2.0 * np.pi)
        - 0.5 * logdet_cov
        - 0.5 * np.sum(zs * zs, axis=1)
    )

    logvals = np.empty(len(zs))
    for i, z in enumerate(zs):
        theta = params_map + cholesky @ z
        log_prior = (
            -0.5 * d * np.log(2.0 * np.pi)
            - np.sum(np.log(prior_std))
            - 0.5 * np.sum(((theta - prior_mean) / prior_std) ** 2)
        )
        logvals[i] = (
            float(state["bayes"].likelihood(theta)) + log_prior - float(logq[i])
        )
    m = float(np.max(logvals))
    return float(m + np.log(np.sum(np.exp(logws + logvals - m))))


def check_marginal_likelihood_fields():
    problem = make_problem("1D Poisson", true_param=2.0, snr=100)
    state = optimize_problem(
        problem, init_params=np.array([1.0]),
        prior_mean=np.array([1.0]), prior_std=np.array([1.0]),
    )
    required = {
        "log_marginal_likelihood",
        "marginal_likelihood",
        "marginal_likelihood_method",
        "log_best_fit_likelihood",
        "log_occam_factor",
        "marginal_likelihood_details",
    }
    assert required.issubset(state)
    assert np.isfinite(state["log_marginal_likelihood"])
    assert state["marginal_likelihood_method"] == "exact-linear-gaussian"
    assert np.isfinite(state["marginal_likelihood"])
    print("[ok] optimize_problem stores marginal-likelihood fields")


def check_exact_marginal_likelihoods():
    configs = {
        "1D Poisson": (2.0, np.array([1.0]), np.array([1.0])),
        "Spherical Poisson": (1.0, np.array([0.5]), np.array([1.0])),
    }
    for model_type, (true_param, prior_mean, prior_std) in configs.items():
        problem = make_problem(model_type, true_param=true_param, snr=100)
        state = optimize_problem(
            problem, init_params=prior_mean.copy(),
            prior_mean=prior_mean, prior_std=prior_std,
        )
        prod = state["log_marginal_likelihood"]
        ref = scalar_exact_log_marginal_likelihood(
            problem, prior_mean, prior_std
        )
        helper = exact_log_marginal_likelihood(problem, prior_mean, prior_std)
        assert abs(prod - ref) < 1e-8, (model_type, prod, ref)
        assert abs(helper["log_marginal_likelihood"] - ref) < 1e-8
        assert state["marginal_likelihood_method"] == "exact-linear-gaussian"
        print(f"[ok] {model_type}: exact ML matches independent scalar "
              f"formula (abs err {abs(prod-ref):.2e})")


def check_laplace_linear_models():
    configs = {
        "1D Poisson": (2.0, np.array([1.0]), np.array([1.0])),
        "Spherical Poisson": (1.0, np.array([0.5]), np.array([1.0])),
    }
    for model_type, (true_param, prior_mean, prior_std) in configs.items():
        problem = make_problem(model_type, true_param=true_param, snr=100)
        state = optimize_problem(
            problem, init_params=prior_mean.copy(),
            prior_mean=prior_mean, prior_std=prior_std,
        )
        lap = laplace_log_marginal_likelihood(state)
        exact = state["log_marginal_likelihood"]
        assert abs(lap["log_marginal_likelihood"] - exact) < 1e-6
        assert abs(
            (lap["log_best_fit_likelihood"] + lap["log_occam_factor"])
            - lap["log_marginal_likelihood"]
        ) < 1e-12
        print(f"[ok] {model_type}: Laplace ML agrees with exact ML "
              f"(abs err {abs(lap['log_marginal_likelihood']-exact):.2e})")


def check_density_laplace_vs_quadrature():
    problem = make_problem(
        "Density Model", true_param=2.0, snr=100, r0=0.05, sigma=0.02
    )
    prior_mean = np.array([1.0, 0.05, 0.02])
    prior_std = np.array([1.0, 0.01, 0.005])
    state = optimize_problem(
        problem, init_params=np.array([1.0, 0.05, 0.02]),
        prior_mean=prior_mean, prior_std=prior_std,
        max_iterations=200,
    )
    lap = laplace_log_marginal_likelihood(state)
    ref = gauss_hermite_log_marginal_likelihood(state, n_nodes=16)
    diff = abs(lap["log_marginal_likelihood"] - ref)
    assert diff < 0.02, (diff, lap["log_marginal_likelihood"], ref)
    assert state["marginal_likelihood_method"] == "laplace"
    print(f"[ok] Density Model: Laplace ML vs Gauss-Hermite "
          f"(abs diff {diff:.3e})")


def check_synthetic_model_recovery():
    for true_model in ("1D Poisson", "Spherical Poisson", "Density Model"):
        for seed in (42, 43):
            problems = make_comparison_problems(
                true_model, snr=100, seed=seed, n_obs=20, n_space=100
            )
            results = compare_models(problems, max_iterations=200)
            assert results[0]["model"] == true_model, (
                true_model, seed, [r["model"] for r in results]
            )
            assert results[0]["posterior_probability"] > 0.99
            assert all(
                0.0 <= r["posterior_probability"] <= 1.0 for r in results
            )
            total = sum(r["posterior_probability"] for r in results)
            assert abs(total - 1.0) < 1e-12
            assert [r["rank"] for r in results] == list(
                range(1, len(results) + 1)
            )
            print(f"[ok] synthetic recovery: true={true_model}, seed={seed}, "
                  f"winner={results[0]['model']}, "
                  f"p={results[0]['posterior_probability']:.6g}")


def check_shared_dataset_validation():
    p1 = make_problem("1D Poisson", true_param=2.0, snr=100)
    p2 = make_problem("Spherical Poisson", true_param=1.0, snr=100)
    # Different observation positions by construction.
    try:
        compare_models({"1D Poisson": p1, "Spherical Poisson": p2})
    except ValueError as exc:
        assert "common design" in str(exc)
    else:
        raise AssertionError("compare_models accepted non-shared data")
    print("[ok] model comparison requires a shared observation design")


def main():
    check_marginal_likelihood_fields()
    check_exact_marginal_likelihoods()
    check_laplace_linear_models()
    check_density_laplace_vs_quadrature()
    check_synthetic_model_recovery()
    check_shared_dataset_validation()
    print("\nALL MODEL COMPARISON TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
PY