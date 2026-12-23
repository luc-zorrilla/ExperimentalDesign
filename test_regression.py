#!/usr/bin/env python3
"""Numerical and launcher regression tests for the inference framework.

Covers the audit fixes:

* tridiagonal solver conventions against dense linear algebra (the original
  sub-diagonal indexing bug would fail these checks),
* cached model operators agree with dense solves and never leak stale state
  between calls (returned arrays are fresh and independent),
* observation operators agree with ``np.interp``,
* analytical adjoint/prior gradients agree with finite differences,
* optimization/MCMC/PCA state carries timings and sensible results,
* Qt platform selection is Wayland-first, offscreen-capable and never forces
  X11/xcb.

Run with ``python test_regression.py``.  No Qt window is opened here.
"""

import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from framework_core import (  # noqa: E402
    BayesianInference,
    tridiagonal_solve,
    tridiagonal_matrix,
    invert_tridiagonal,
)
from live_gui.pipeline import (  # noqa: E402
    make_problem,
    optimize_problem,
    run_pca_sampling,
    run_mcmc_sampling,
    run_inference,
    spherical_operator,
)
from test_1d_poisson import Poisson1D  # noqa: E402
from test_spherical_poisson import SphericalPoisson  # noqa: E402
from test_density_model import DensityModel  # noqa: E402


def check_tridiagonal_helpers():
    rng = np.random.default_rng(0)
    n = 25
    a = rng.normal(size=n)
    b = 4.0 + rng.random(n)
    c = rng.normal(size=n)
    rhs = rng.normal(size=n)

    # Convention: a[0] is unused; row i>0 uses a[i] as sub-diagonal.
    mat = tridiagonal_matrix(a, b, c)
    x_direct = np.linalg.solve(mat, rhs)
    x_thomas = tridiagonal_solve(a, b, c, rhs)
    assert np.max(np.abs(x_thomas - x_direct)) < 1e-12
    inv = invert_tridiagonal(a, b, c)
    assert np.max(np.abs(inv @ mat - np.eye(n))) < 1e-12
    print("[ok] tridiagonal helpers match dense solve/inverse")


def check_model_solvers():
    n = 100
    a, A = 0.01, 0.1
    r = np.linspace(a, A, n)
    alpha, beta, gamma = spherical_operator(r)
    dense_op = tridiagonal_matrix(alpha, beta, gamma)
    dense_inv = np.linalg.inv(dense_op)
    assert dense_op.shape == (n - 1, n - 1)

    # 1D Poisson: sine RHS scales linearly with alpha and matches the exact
    # solution u(x) = alpha sin(pi x) / pi^2 to second order.
    model_1d = Poisson1D(alpha=1.7, u0=0.0, n_space=n)
    x = np.linspace(0.0, 1.0, n)
    dx = x[1] - x[0]
    u_1d = model_1d.solve_primal(np.array([1.7]))
    interior_ref = np.linalg.solve(
        tridiagonal_matrix(np.ones(n - 2), -2 * np.ones(n - 2),
                           np.ones(n - 2)),
        -dx**2 * 1.7 * np.sin(np.pi * x[1:-1]),
    )
    assert np.max(np.abs(u_1d[1:-1] - interior_ref)) < 1e-12
    assert u_1d[0] == 0.0 and u_1d[-1] == 0.0
    exact_1d = 1.7 * np.sin(np.pi * x) / np.pi**2
    assert np.max(np.abs(u_1d - exact_1d)) < 5e-5

    # Spherical uniform density: unknowns are r[:-1]; outer node is fixed 0.
    model_sph = SphericalPoisson(Q=0.8, a=a, A=A, n_space=n)
    u_sph = model_sph.solve_primal(np.array([0.8]))
    volume = 4.0 / 3.0 * np.pi * (A**3 - a**3)
    rhs_sph = -np.ones(n - 1) * 0.8 / volume
    ref_sph = dense_inv @ rhs_sph
    res_sph = dense_op @ ref_sph - rhs_sph
    assert np.max(np.abs(res_sph)) < 1e-9
    assert np.max(np.abs(u_sph[:-1] - ref_sph)) < 1e-12
    assert u_sph[-1] == 0.0
    exact_sph = (0.8 / volume) * (
        a**3 / 3.0 * (1.0 / A - 1.0 / r) + (A**2 - r**2) / 6.0
    )
    assert np.max(np.abs(u_sph - exact_sph)) < 5e-5

    # Density model: unknowns are r[:-1] and match the dense operator solve.
    params = np.array([2.0, 0.05, 0.02])
    model_den = DensityModel(A=params[0], r0=params[1], sigma=params[2],
                             a=a, A_outer=A, n_space=n)
    u_den = model_den.solve_primal(params)
    rho = model_den.density(r, params)
    rhs_den = -rho[:-1]
    ref_den = dense_inv @ rhs_den
    res_den = dense_op @ ref_den - rhs_den
    assert np.max(np.abs(res_den)) < 1e-9
    assert np.max(np.abs(u_den[:-1] - ref_den)) < 1e-12
    assert u_den[-1] == 0.0

    # Cached solves must return fresh arrays (no aliasing/stale state).
    u_first = model_sph.solve_primal(np.array([0.8]))
    u_saved = u_first.copy()
    u_second = model_sph.solve_primal(np.array([0.4]))
    assert np.max(np.abs(u_first - u_second)) > 1e-6
    assert np.max(np.abs(u_second - 0.5 * u_saved)) < 1e-12
    u_third = model_sph.solve_primal(np.array([0.8]))
    assert np.max(np.abs(u_third - u_saved)) < 1e-12
    print("[ok] model solvers match dense/exact references; caches return "
          "fresh arrays")


def check_problems_and_gradients():
    setups = [
        ("1D Poisson", 2.0, {}, np.array([1.3])),
        ("Spherical Poisson", 1.0, {}, np.array([0.7])),
        ("Density Model", 2.0, {"r0": 0.05, "sigma": 0.02},
         np.array([1.7, 0.045, 0.017])),
    ]
    for model_type, true_param, kwargs, test_params in setups:
        prob = make_problem(model_type, true_param=true_param, snr=100,
                            **kwargs)

        # Pipeline solve agrees with the corresponding model class.
        sol = prob.solve(prob.true_params)
        sol_ref = prob.model.solve_primal(prob.true_params)
        assert np.max(np.abs(sol - sol_ref)) < 1e-12, model_type
        assert np.max(np.abs(
            prob.observe(sol) - np.interp(prob.x_obs, prob.x_grid, sol)
        )) < 1e-12, model_type

        # Adjoint field is finite, non-trivial and zero at Dirichlet boundary.
        adj = prob.solve_adjoint(prob.true_params,
                                 prob.observe(sol) - prob.noisy_data)
        assert adj.shape == (prob.n_space,)
        assert np.all(np.isfinite(adj))
        assert np.max(np.abs(adj)) > 1e-15
        assert abs(adj[-1]) < 1e-15

        # Analytical gradient of log posterior matches central differences.
        bayes, _, _ = prob.make_inference(test_params,
                                          np.ones_like(test_params))
        g_an = bayes.gradient_log_posterior(test_params)
        eps = 1e-6
        g_fd = np.zeros_like(test_params)
        for i in range(len(test_params)):
            pp = test_params.copy()
            pm = test_params.copy()
            pp[i] += eps
            pm[i] -= eps
            g_fd[i] = (bayes.log_posterior(pp) -
                       bayes.log_posterior(pm)) / (2 * eps)
        rel = np.max(np.abs(g_an - g_fd)) / max(1.0, np.max(np.abs(g_fd)))
        assert rel < 1e-6, f"{model_type}: gradient mismatch rel={rel}"
        print(f"[ok] {model_type}: solve/observe/adjoint/gradient consistency "
              f"(rel grad err {rel:.1e})")

    # Full-covariance prior gradient (non-diagonal covariance).
    cov = np.array([[2.0, 0.3], [0.3, 1.0]])
    mean = np.array([1.0, -0.5])
    prec = np.linalg.inv(cov)

    def prior(p):
        d = np.asarray(p, dtype=float) - mean
        return -0.5 * float(d @ prec @ d)

    bayes_cov = BayesianInference(
        likelihood=lambda p: 0.0, prior=prior,
        prior_mean=mean, prior_covariance=cov,
    )
    p0 = np.array([0.4, 0.8])
    g_prior = bayes_cov.gradient_prior(p0)
    g_prior_ref = prec @ (mean - p0)
    assert np.max(np.abs(g_prior - g_prior_ref)) < 1e-12
    assert np.max(np.abs(bayes_cov.gradient_log_posterior(p0) -
                         g_prior_ref)) < 1e-12
    print("[ok] full-covariance Gaussian prior gradient uses precision matrix")


def check_pipeline_state():
    prob = make_problem("Density Model", true_param=2.0, snr=100,
                        r0=0.05, sigma=0.02)
    init = np.array([1.0, 0.05, 0.02])
    prior_mean = np.array([1.0, 0.05, 0.02])
    prior_std = np.array([1.0, 0.01, 0.005])
    state = optimize_problem(prob, init, prior_mean, prior_std,
                             max_iterations=200)
    assert state["converged"]
    assert np.allclose(state["params_map"],
                       [2.0, 0.05, 0.02], atol=0.05, rtol=0)
    assert state["timings"]["optimization"] > 0.0
    pca = run_pca_sampling(state, n_samples=128)
    assert pca.shape == (128, 3) and np.all(np.isfinite(pca))
    assert state["timings"]["pca"] > 0.0
    chain = run_mcmc_sampling(state, n_samples=300, burn_in=100)
    assert chain.shape == (300, 3) and np.all(np.isfinite(chain))
    assert 0.05 < state["mcmc_acceptance"] < 0.95
    assert state["timings"]["mcmc"] > 0.0

    full_state = run_inference(
        prob, init, prior_mean, prior_std,
        n_pca_samples=100, n_mcmc_samples=250, n_mcmc_burn=100,
        max_iterations=200,
    )
    timings = full_state["timings"]
    for key in ("optimization", "pca", "mcmc", "full"):
        assert key in timings and timings[key] > 0.0
    assert timings["full"] >= timings["optimization"]
    assert timings["full"] < 5.0, "full pipeline unexpectedly slow"
    assert full_state["pca_samples"].shape[1] == 3
    assert full_state["mcmc_samples"].shape[1] == 3
    print(f"[ok] pipeline state/timings: full={timings['full']*1e3:.1f} ms, "
          f"opt={timings['optimization']*1e3:.1f} ms, "
          f"pca={timings['pca']*1e3:.1f} ms, "
          f"mcmc={timings['mcmc']*1e3:.1f} ms")


def check_platform_selection():
    code = (
        "import os, sys; "
        "from live_gui.app import _configure_qt_platform; "
        "argv = [a for a in sys.argv[1:]]; "
        "sel = _configure_qt_platform(argv); "
        "print('|'.join([sel, os.environ.get('QT_QPA_PLATFORM', ''), "
        "','.join(argv)]))"
    )
    base_env = {k: v for k, v in os.environ.items()
                if k not in ("QT_QPA_PLATFORM", "WAYLAND_DISPLAY",
                             "XDG_SESSION_TYPE", "BAYES_GUI_OFFSCREEN")}
    cases = [
        ({"WAYLAND_DISPLAY": "wayland-0"}, "wayland", "wayland", []),
        ({"XDG_SESSION_TYPE": "wayland"}, "wayland", "wayland", []),
        ({"WAYLAND_DISPLAY": "wayland-0",
          "XDG_SESSION_TYPE": "wayland",
          "QT_QPA_PLATFORM": "offscreen"}, "offscreen", "offscreen", []),
        ({"WAYLAND_DISPLAY": "wayland-0",
          "XDG_SESSION_TYPE": "wayland",
          "BAYES_GUI_OFFSCREEN": "1"}, "offscreen", "offscreen", []),
        ({"WAYLAND_DISPLAY": "wayland-0"}, "offscreen", "offscreen",
         ["--offscreen"]),
    ]
    for env_over, exp_sel, exp_env, args in cases:
        env = dict(base_env)
        env.update(env_over)
        result = subprocess.run([sys.executable, "-c", code, *args],
                                cwd=ROOT, env=env,
                                capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        sel, qt_platform, argv = result.stdout.strip().split("|")
        assert sel == exp_sel, (env_over, sel, exp_sel)
        assert qt_platform == exp_env, (env_over, qt_platform, exp_env)
        assert "--offscreen" not in argv
        assert "xcb" not in qt_platform
    print("[ok] platform selection: Wayland-first, offscreen works, never xcb")


def main():
    check_tridiagonal_helpers()
    check_model_solvers()
    check_problems_and_gradients()
    check_pipeline_state()
    check_platform_selection()
    print("\nALL REGRESSION TESTS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
