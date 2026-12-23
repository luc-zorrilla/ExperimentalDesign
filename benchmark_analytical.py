#!/usr/bin/env python3
"""Analytical and semi-analytical benchmarks for the forward/adjoint solvers.

See ``ANALYTICAL_BENCHMARKS.md`` for the derivations and sign conventions.

Benchmarked cases
-----------------
Forward:
  * 1D Poisson ``-u'' = alpha sin(pi x)`` against the exact sine solution.
  * Uniform-charge spherical Poisson against the closed-form radial solution.
  * Gaussian-density spherical Poisson against the Green's-function integral
    evaluated with high-order Gauss-Legendre quadrature.

Adjoint:
  * 1D operator ``lambda'' = g(x)`` with ``g(x) = sin(pi x) + 1/2`` against
    the exact quadratic/sine solution.
  * Radial spherical operator ``Delta lambda = 1`` with ``lambda'(a)=0``,
    ``lambda(A)=0`` against the closed-form solution.

Exact-posterior MCMC:
  * The 1D Poisson and uniform-charge spherical problems are linear in their
    scalar parameters, so their posteriors are exactly Gaussian.  Multi-chain
    random-walk MCMC samples are compared with the analytical posterior mean
    and standard deviation.

The script exits non-zero if the second-order convergence or exact-posterior
MCMC expectations are not met.  The density case is diagnostic in the test
suite, but is checked here with a high-accuracy quadrature reference.
"""

import sys

import numpy as np

from framework_core import (
    MCMCSampler,
    tridiagonal_matrix,
    spherical_radial_operator,
)
from live_gui.pipeline import (
    make_problem,
    optimize_problem,
    compute_log_marginal_likelihood,
    laplace_log_marginal_likelihood,
)
from test_1d_poisson import Poisson1D
from test_spherical_poisson import SphericalPoisson
from test_density_model import DensityModel


GRIDS = (25, 50, 100, 200, 400)
N_QUAD = 128
A_INNER = 0.01
A_OUTER = 0.1
MCMC_SEEDS = (42, 43, 44, 45)
MCMC_SAMPLES = 5000
MCMC_BURN_IN = 1000
MCMC_MEAN_Z_LIMIT = 0.10
MCMC_STD_REL_LIMIT = 0.05
MCMC_ACCEPTANCE_RANGE = (0.20, 0.60)
GH_NODES = 24


# ---------------------------------------------------------------------------
# Reference solutions
# ---------------------------------------------------------------------------

def uniform_spherical_exact(r, Q, a=A_INNER, A=A_OUTER):
    """Exact phi(r) for Delta phi = -rho, phi'(a)=0, phi(A)=0."""
    r = np.asarray(r, dtype=float)
    rho = Q / (4.0 / 3.0 * np.pi * (A**3 - a**3))
    return rho * (
        a**3 / 3.0 * (1.0 / A - 1.0 / r)
        + (A**2 - r**2) / 6.0
    )


def density_green_potential(r_eval, params, a=A_INNER, A=A_OUTER,
                            n_quad=N_QUAD):
    """Evaluate phi(r) = int_a^A rho(s) s^2 (1/max(r,s) - 1/A) ds.

    The integral is split at ``s = r`` and evaluated with Gauss-Legendre
    quadrature so the integrand is smooth in both sub-intervals.
    """
    amps, r0, sigma = (float(params[0]), float(params[1]), float(params[2]))
    r_eval = np.asarray(r_eval, dtype=float)
    xi, wi = np.polynomial.legendre.leggauss(n_quad)
    out = np.zeros_like(r_eval)

    def rho(s):
        return amps * np.exp(-(s - r0) ** 2 / (2.0 * sigma ** 2))

    for k, r in enumerate(r_eval):
        if r > a:
            s = 0.5 * (r - a) * xi + 0.5 * (r + a)
            w = 0.5 * (r - a) * wi
            out[k] += np.sum(w * rho(s) * s * s * (1.0 / r - 1.0 / A))
        if r < A:
            s = 0.5 * (A - r) * xi + 0.5 * (A + r)
            w = 0.5 * (A - r) * wi
            out[k] += np.sum(w * rho(s) * s * s * (1.0 / s - 1.0 / A))
    return out


def adjoint_1d_exact(x):
    """Exact lambda solving lambda'' = sin(pi x) + 1/2, lambda(0)=lambda(1)=0."""
    x = np.asarray(x, dtype=float)
    return 0.25 * (x * x - x) - np.sin(np.pi * x) / np.pi**2


def adjoint_spherical_exact(r, a=A_INNER, A=A_OUTER):
    """Exact lambda solving Delta lambda = 1, lambda'(a)=0, lambda(A)=0."""
    r = np.asarray(r, dtype=float)
    return -(
        a**3 / 3.0 * (1.0 / A - 1.0 / r)
        + (A**2 - r**2) / 6.0
    )


# ---------------------------------------------------------------------------
# Exact scalar linear-Gaussian posterior
# ---------------------------------------------------------------------------

def exact_scalar_linear_posterior(problem, prior_mean, prior_std):
    """Return the exact posterior mean and standard deviation.

    The 1D and spherical problem maps are linear in a single scalar parameter,
    ``u(theta) = theta * u(1)``.  For a scalar Gaussian prior and Gaussian
    observation noise the posterior is Gaussian with

        precision = 1 / prior_std**2 + ||H u(1)||**2 / noise_sigma**2,
        mean = (prior_mean / prior_std**2
                + (H u(1)) @ y / noise_sigma**2) / precision.
    """
    basis_obs = np.asarray(
        problem.observe(problem.solve(np.array([1.0]))), dtype=float
    )
    data = np.asarray(problem.noisy_data, dtype=float)
    mean_prior = float(np.asarray(prior_mean, dtype=float).reshape(-1)[0])
    std_prior = float(np.asarray(prior_std, dtype=float).reshape(-1)[0])
    noise_var = float(problem.noise_sigma) ** 2

    prior_precision = 1.0 / std_prior**2
    data_precision = float(basis_obs @ basis_obs) / noise_var
    precision = prior_precision + data_precision
    mean = (
        mean_prior * prior_precision
        + float(basis_obs @ data) / noise_var
    ) / precision
    std = 1.0 / np.sqrt(precision)
    return float(mean), float(std)


def hessian_proposal_covariance(hessian):
    """MCMC proposal covariance matching the pipeline's Laplace construction."""
    hessian = np.asarray(hessian, dtype=float)
    d = hessian.shape[0]
    eigvals, eigvecs = np.linalg.eigh(hessian)
    eigvals = np.maximum(eigvals, 1e-8)
    cov = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
    return cov * (2.38**2 / d)


# ---------------------------------------------------------------------------
# Tables and convergence helpers
# ---------------------------------------------------------------------------

def error_norms(numerical, exact):
    diff = np.asarray(numerical, dtype=float) - np.asarray(exact, dtype=float)
    l2 = float(np.sqrt(np.mean(diff * diff)))
    linf = float(np.max(np.abs(diff)))
    return l2, linf


def add_orders(rows):
    """Append order columns to a list of rows (n, h, l2, linf)."""
    out = []
    for i, (n, h, l2, linf) in enumerate(rows):
        if i == 0:
            out.append((n, h, l2, None, linf, None))
        else:
            prev_n, prev_h, prev_l2, prev_linf = rows[i - 1]
            factor = np.log(prev_h / h)
            order_l2 = np.log(prev_l2 / l2) / factor
            order_linf = np.log(prev_linf / linf) / factor
            out.append((n, h, l2, order_l2, linf, order_linf))
    return out


def print_table(title, rows):
    print(f"\n{title}")
    print("-" * len(title))
    print(f"{'n':>5} {'h':>11} {'L2 (rms)':>12} {'order':>7} "
          f"{'Linf':>12} {'order':>7}")
    for n, h, l2, order_l2, linf, order_linf in rows:
        o2 = "   -  " if order_l2 is None else f"{order_l2:6.2f}"
        oi = "   -  " if order_linf is None else f"{order_linf:6.2f}"
        print(f"{n:5d} {h:11.3e} {l2:12.3e} {o2} {linf:12.3e} {oi}")


# ---------------------------------------------------------------------------
# Forward benchmarks
# ---------------------------------------------------------------------------

def run_forward_benchmarks():
    cases = {}

    # 1D Poisson
    rows = []
    alpha = 2.0
    for n in GRIDS:
        x = np.linspace(0.0, 1.0, n)
        h = x[1] - x[0]
        model = Poisson1D(alpha=alpha, u0=0.0, n_space=n)
        u = model.solve_primal(np.array([alpha]))
        exact = alpha * np.sin(np.pi * x) / np.pi**2
        rows.append((n, h, *error_norms(u, exact)))
    cases["1D forward"] = add_orders(rows)

    # Uniform-charge spherical Poisson
    rows = []
    Q = 1.0
    for n in GRIDS:
        r = np.linspace(A_INNER, A_OUTER, n)
        h = r[1] - r[0]
        model = SphericalPoisson(Q=Q, a=A_INNER, A=A_OUTER, n_space=n)
        u = model.solve_primal(np.array([Q]))
        exact = uniform_spherical_exact(r, Q)
        rows.append((n, h, *error_norms(u, exact)))
    cases["Spherical uniform forward"] = add_orders(rows)

    # Gaussian density model (quadrature reference)
    rows = []
    params = np.array([2.0, 0.05, 0.02])
    for n in GRIDS:
        r = np.linspace(A_INNER, A_OUTER, n)
        h = r[1] - r[0]
        model = DensityModel(A=params[0], r0=params[1], sigma=params[2],
                             a=A_INNER, A_outer=A_OUTER, n_space=n)
        u = model.solve_primal(params)
        exact = density_green_potential(r, params)
        rows.append((n, h, *error_norms(u, exact)))
    cases["Density forward (quadrature ref)"] = add_orders(rows)

    return cases


# ---------------------------------------------------------------------------
# Adjoint benchmarks
# ---------------------------------------------------------------------------

def run_adjoint_benchmarks():
    cases = {}

    # 1D: solve lambda'' = g using operator dx^2 * Delta.
    rows = []
    for n in GRIDS:
        x = np.linspace(0.0, 1.0, n)
        h = x[1] - x[0]
        g = np.sin(np.pi * x[1:-1]) + 0.5
        raw = tridiagonal_matrix(
            np.ones(n - 2), -2.0 * np.ones(n - 2), np.ones(n - 2)
        )
        lam = np.zeros(n)
        lam[1:-1] = np.linalg.solve(raw, h * h * g)
        exact = adjoint_1d_exact(x)
        rows.append((n, h, *error_norms(lam, exact)))
    cases["1D adjoint"] = add_orders(rows)

    # Spherical: Delta lambda = 1 with Neumann inner / Dirichlet outer BCs.
    rows = []
    for n in GRIDS:
        r = np.linspace(A_INNER, A_OUTER, n)
        h = r[1] - r[0]
        alpha, beta, gamma = spherical_radial_operator(r)
        op = tridiagonal_matrix(alpha, beta, gamma)
        lam = np.zeros(n)
        lam[:-1] = np.linalg.solve(op, np.ones(n - 1))
        exact = adjoint_spherical_exact(r)
        rows.append((n, h, *error_norms(lam, exact)))
    cases["Spherical adjoint"] = add_orders(rows)

    return cases


# ---------------------------------------------------------------------------
# Exact-posterior MCMC benchmarks
# ---------------------------------------------------------------------------

def run_mcmc_benchmarks():
    configs = {
        "1D Poisson": {
            "true_param": 2.0,
            "prior_mean": np.array([1.0]),
            "prior_std": np.array([1.0]),
            "init_params": np.array([1.0]),
        },
        "Spherical Poisson": {
            "true_param": 1.0,
            "prior_mean": np.array([0.5]),
            "prior_std": np.array([1.0]),
            "init_params": np.array([0.5]),
        },
    }
    cases = {}

    for model_type, cfg in configs.items():
        problem = make_problem(
            model_type, true_param=cfg["true_param"], snr=100.0
        )
        exact_mean, exact_std = exact_scalar_linear_posterior(
            problem, cfg["prior_mean"], cfg["prior_std"]
        )
        state = optimize_problem(
            problem,
            init_params=cfg["init_params"],
            prior_mean=cfg["prior_mean"],
            prior_std=cfg["prior_std"],
        )
        proposal_cov = hessian_proposal_covariance(state["hessian"])

        chains = []
        acceptance_rates = []
        for seed in MCMC_SEEDS:
            sampler = MCMCSampler(
                n_samples=MCMC_SAMPLES,
                burn_in=MCMC_BURN_IN,
                proposal_cov=proposal_cov,
                seed=seed,
            )
            chains.append(
                sampler.sample(state["bayes"].log_posterior,
                               state["params_map"])
            )
            acceptance_rates.append(float(sampler.acceptance_rate))

        samples = np.concatenate(chains, axis=0)
        mcmc_mean = float(np.mean(samples[:, 0]))
        mcmc_std = float(np.std(samples[:, 0], ddof=1))
        cases[model_type] = {
            "exact_mean": exact_mean,
            "exact_std": exact_std,
            "mcmc_mean": mcmc_mean,
            "mcmc_std": mcmc_std,
            "mean_error_z": abs(mcmc_mean - exact_mean) / exact_std,
            "std_error_rel": abs(mcmc_std - exact_std) / exact_std,
            "acceptance": float(np.mean(acceptance_rates)),
            "n_samples_total": int(samples.shape[0]),
        }

    return cases


# ---------------------------------------------------------------------------
# Marginal likelihood benchmarks
# ---------------------------------------------------------------------------

def scalar_exact_log_marginal_likelihood(problem, prior_mean, prior_std):
    """Independent scalar closed-form marginal likelihood.

    For a scalar linear model ``y = theta * j + eps`` with
    ``theta ~ N(mu0, sigma0^2)`` and ``eps ~ N(0, sigma_n^2 I)``, the
    marginal covariance is ``sigma_n^2 I + sigma0^2 j j^T``.  Its determinant
    and quadratic form are evaluated with the matrix-determinant lemma and
    Sherman-Morrison formula, without using the pipeline's dense-matrix
    implementation.
    """
    j = np.asarray(problem.observe(problem.solve(np.array([1.0]))), dtype=float)
    y = np.asarray(problem.noisy_data, dtype=float)
    prior_mean = float(np.asarray(prior_mean, dtype=float).reshape(-1)[0])
    prior_std = float(np.asarray(prior_std, dtype=float).reshape(-1)[0])
    sigma_n = float(problem.noise_sigma)
    n = len(y)

    jTj = float(j @ j)
    mean_y = prior_mean * j
    residual = y - mean_y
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
    return (
        -0.5 * n * np.log(2.0 * np.pi)
        - 0.5 * logdet
        - 0.5 * quad
    )


def gauss_hermite_log_marginal_likelihood(state, n_nodes=GH_NODES):
    """Gauss-Hermite reference for the density-model marginal likelihood.

    The integrand is sampled around the Laplace posterior, so the reference
    is most accurate for the weakly nonlinear density model.
    """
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
    if sign <= 0:
        raise ValueError("Posterior covariance is not positive definite")
    logq = (
        -0.5 * d * np.log(2.0 * np.pi)
        - 0.5 * logdet_cov
        - 0.5 * np.sum(zs * zs, axis=1)
    )

    logvals = np.empty(len(zs))
    for i, z in enumerate(zs):
        theta = params_map + cholesky @ z
        logvals[i] = (
            float(state["bayes"].likelihood(theta))
            + (
                -0.5 * len(theta) * np.log(2.0 * np.pi)
                - np.sum(np.log(prior_std))
                - 0.5 * np.sum(((theta - prior_mean) / prior_std) ** 2)
            )
            - float(logq[i])
        )
    m = float(np.max(logvals))
    return float(m + np.log(np.sum(np.exp(logws + logvals - m))))


def run_marginal_likelihood_benchmarks():
    cases = {}
    configs = {
        "1D Poisson": {
            "true_param": 2.0,
            "prior_mean": np.array([1.0]),
            "prior_std": np.array([1.0]),
            "init_params": np.array([1.0]),
            "exact": True,
        },
        "Spherical Poisson": {
            "true_param": 1.0,
            "prior_mean": np.array([0.5]),
            "prior_std": np.array([1.0]),
            "init_params": np.array([0.5]),
            "exact": True,
        },
        "Density Model": {
            "true_param": 2.0,
            "prior_mean": np.array([1.0, 0.05, 0.02]),
            "prior_std": np.array([1.0, 0.01, 0.005]),
            "init_params": np.array([1.0, 0.05, 0.02]),
            "exact": False,
        },
    }
    for model_type, cfg in configs.items():
        problem = make_problem(
            model_type,
            true_param=cfg["true_param"],
            snr=100.0,
            r0=0.05,
            sigma=0.02,
        )
        state = optimize_problem(
            problem,
            init_params=cfg["init_params"],
            prior_mean=cfg["prior_mean"],
            prior_std=cfg["prior_std"],
            max_iterations=200,
        )
        ml = compute_log_marginal_likelihood(state)
        lap = laplace_log_marginal_likelihood(state)
        case = {
            "laplace_log_ml": float(lap["log_marginal_likelihood"]),
            "production_log_ml": float(ml["log_marginal_likelihood"]),
            "production_method": ml["method"],
        }
        if cfg["exact"]:
            exact_scalar = scalar_exact_log_marginal_likelihood(
                problem, cfg["prior_mean"], cfg["prior_std"]
            )
            case["exact_scalar_log_ml"] = float(exact_scalar)
            case["exact_pipeline_log_ml"] = float(
                ml["log_marginal_likelihood"]
            )
            case["exact_vs_scalar_abs"] = abs(
                ml["log_marginal_likelihood"] - exact_scalar
            )
            case["laplace_vs_exact_abs"] = abs(
                lap["log_marginal_likelihood"]
                - ml["log_marginal_likelihood"]
            )
        else:
            ref = gauss_hermite_log_marginal_likelihood(state, GH_NODES)
            case["gauss_hermite_log_ml"] = float(ref)
            case["laplace_vs_gh_abs"] = abs(
                lap["log_marginal_likelihood"] - ref
            )
        cases[model_type] = case
    return cases


def print_marginal_likelihood_table(cases):
    print("\nMarginal likelihood benchmarks")
    print("-" * 95)
    print(f"{'model':<20} {'production':>12} {'scalar/exact':>14} "
          f"{'Laplace':>12} {'reference':>12} {'abs diff':>12}")
    for name, res in cases.items():
        if "exact_scalar_log_ml" in res:
            scalar = res["exact_scalar_log_ml"]
            reference = res["exact_pipeline_log_ml"]
            diff = res["exact_vs_scalar_abs"]
        else:
            scalar = float("nan")
            reference = res["gauss_hermite_log_ml"]
            diff = res["laplace_vs_gh_abs"]
        print(
            f"{name:<20} {res['production_log_ml']:12.6f} "
            f"{scalar:14.6f} {res['laplace_log_ml']:12.6f} "
            f"{reference:12.6f} {diff:12.3e}"
        )


def validate_marginal_likelihood(cases):
    failures = []
    for name, res in cases.items():
        if "exact_vs_scalar_abs" in res:
            if res["exact_vs_scalar_abs"] > 1e-8:
                failures.append(f"ML exact/scalar {name}")
            if res["laplace_vs_exact_abs"] > 1e-6:
                failures.append(f"ML Laplace/exact {name}")
            status = "ok" if (
                res["exact_vs_scalar_abs"] <= 1e-8
                and res["laplace_vs_exact_abs"] <= 1e-6
            ) else "FAIL"
            print(
                f"[{status}] ML {name}: exact-vs-scalar="
                f"{res['exact_vs_scalar_abs']:.3e} (limit 1e-8), "
                f"Laplace-vs-exact={res['laplace_vs_exact_abs']:.3e} "
                f"(limit 1e-6)"
            )
        else:
            if res["laplace_vs_gh_abs"] > 0.02:
                failures.append(f"ML Laplace/GH {name}")
            status = "ok" if res["laplace_vs_gh_abs"] <= 0.02 else "FAIL"
            print(
                f"[{status}] ML {name}: Laplace-vs-Gauss-Hermite="
                f"{res['laplace_vs_gh_abs']:.3e} (limit 2e-2)"
            )
    return failures


def print_mcmc_table(cases):
    total_per_chain = MCMC_SAMPLES
    print("\nExact-posterior MCMC benchmarks "
          f"({len(MCMC_SEEDS)} chains x {total_per_chain} retained samples, "
          f"burn-in {MCMC_BURN_IN})")
    print("-" * 105)
    print(f"{'model':<20} {'exact mean':>13} {'MCMC mean':>13} "
          f"{'|dmean|/sd':>11} {'exact std':>12} {'MCMC std':>12} "
          f"{'|dstd|/sd':>10} {'accept':>8}")
    for name, res in cases.items():
        print(
            f"{name:<20} {res['exact_mean']:13.7f} "
            f"{res['mcmc_mean']:13.7f} {res['mean_error_z']:11.4f} "
            f"{res['exact_std']:12.7f} {res['mcmc_std']:12.7f} "
            f"{res['std_error_rel']:10.5f} {res['acceptance']:8.4f}"
        )


def validate_mcmc(cases):
    failures = []
    acc_low, acc_high = MCMC_ACCEPTANCE_RANGE
    for name, res in cases.items():
        ok = (
            res["mean_error_z"] <= MCMC_MEAN_Z_LIMIT
            and res["std_error_rel"] <= MCMC_STD_REL_LIMIT
            and acc_low <= res["acceptance"] <= acc_high
        )
        status = "ok" if ok else "FAIL"
        print(
            f"[{status}] MCMC {name}: |mean error|/sd="
            f"{res['mean_error_z']:.4f} (limit {MCMC_MEAN_Z_LIMIT:.2f}), "
            f"|std error|/std={res['std_error_rel']:.4f} "
            f"(limit {MCMC_STD_REL_LIMIT:.2f}), "
            f"acceptance={res['acceptance']:.4f} "
            f"({acc_low:.2f}-{acc_high:.2f})"
        )
        if not ok:
            failures.append(f"MCMC {name}")
    return failures


def validate(cases, requirements):
    failures = []
    for name, (max_l2, min_order) in requirements.items():
        rows = cases[name]
        last = rows[-1]
        final_l2 = last[2]
        final_order = last[3]
        ok = (final_l2 <= max_l2) and (final_order is not None
                                       and final_order >= min_order)
        status = "ok" if ok else "FAIL"
        print(f"[{status}] {name}: final L2={final_l2:.3e} "
              f"(limit {max_l2:.1e}), order={final_order:.2f} "
              f"(min {min_order:.2f})")
        if not ok:
            failures.append(name)
    return failures


def main():
    forward = run_forward_benchmarks()
    adjoint = run_adjoint_benchmarks()
    mcmc = run_mcmc_benchmarks()
    ml = run_marginal_likelihood_benchmarks()

    for title, rows in forward.items():
        print_table(title, rows)
    for title, rows in adjoint.items():
        print_table(title, rows)
    print_mcmc_table(mcmc)
    print_marginal_likelihood_table(ml)

    print("\nConvergence checks (finest grid n=400):")
    requirements = {
        "1D forward": (2e-6, 1.8),
        "Spherical uniform forward": (1e-6, 1.8),
        "Density forward (quadrature ref)": (1e-7, 1.8),
        "1D adjoint": (1e-6, 1.8),
        "Spherical adjoint": (1e-7, 1.8),
    }
    failures = validate({**forward, **adjoint}, requirements)
    print("\nExact-posterior MCMC checks:")
    failures += validate_mcmc(mcmc)
    print("\nMarginal-likelihood checks:")
    failures += validate_marginal_likelihood(ml)
    if failures:
        print("\nBENCHMARKS FAILED: " + ", ".join(failures))
        return 1
    print("\nALL ANALYTICAL BENCHMARKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
