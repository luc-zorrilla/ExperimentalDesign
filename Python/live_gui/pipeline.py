"""Inference pipeline helpers for the GUI.

Encapsulates the model problems and the Bayesian inference steps
(BFGS optimization, PCA posterior sampling, MCMC sampling and adjoint
field computation) for all supported model types.
"""

import time

import numpy as np

from framework_core import (
    GaussianNoiseModel,
    BayesianInference,
    BFGSOptimizer,
    PCASampler,
    MCMCSampler,
    numerical_hessian,
    tridiagonal_solve,
    invert_tridiagonal,
    spherical_radial_operator,
)
from test_1d_poisson import Poisson1D
from test_spherical_poisson import SphericalPoisson
from test_density_model import DensityModel

try:
    from scipy.optimize import minimize as _scipy_minimize
except Exception:  # pragma: no cover - optional SciPy acceleration
    _scipy_minimize = None


# ---------------------------------------------------------------------------
# Small numerical helpers
# ---------------------------------------------------------------------------

def interpolation_adjoint(x_grid, x_obs, residual_obs):
    """Adjoint of linear interpolation.

    Distributes observation residuals back onto neighbouring grid points
    with the same linear weights used by ``np.interp``.
    """
    g = np.zeros_like(x_grid)
    idx = np.searchsorted(x_grid, x_obs) - 1
    idx = np.clip(idx, 0, len(x_grid) - 2)

    dx = x_grid[idx + 1] - x_grid[idx]
    t = (x_obs - x_grid[idx]) / dx

    np.add.at(g, idx, (1.0 - t) * residual_obs)
    np.add.at(g, idx + 1, t * residual_obs)
    return g


def spherical_operator(r, dr=None):
    """Build the radial spherical Laplacian with Neumann inner BC.

    Delegates to :func:`framework_core.spherical_radial_operator`.  Unknowns
    are the inner boundary node and interior nodes ``r[:-1]``; the outer
    node ``r[-1]`` is eliminated through the Dirichlet condition.  ``dr`` is
    accepted for backwards compatibility but the grid spacing is taken from
    ``r``.
    """
    return spherical_radial_operator(r)


# ---------------------------------------------------------------------------
# Problems
# ---------------------------------------------------------------------------

class BaseProblem:
    """Common interface for GUI inference problems."""

    model_type = ""
    param_names = []
    x_grid = None
    x_obs = None
    noisy_data = None
    noise_sigma = 0.01
    true_params = None
    true_solution = None
    signal_rms = None
    linear_in_parameters = False

    def __init__(self, true_param=2.0, noise_sigma=0.01, n_obs=20,
                 n_space=100, seed=42):
        self.noise_sigma = noise_sigma
        self.n_obs = n_obs
        self.n_space = n_space
        self.seed = seed
        self.x_obs = self._make_obs_positions()
        self._setup(true_param)
        self._build_observation_matrix()
        self._generate_data()

    # -- to be implemented by subclasses ------------------------------------
    def _make_obs_positions(self):
        raise NotImplementedError

    def _setup(self, true_param):
        raise NotImplementedError

    def solve(self, params):
        """Solve primal model, return full solution on x_grid."""
        raise NotImplementedError

    def observe(self, solution):
        """Observe a full-grid solution at the observation positions."""
        return self._obs_matrix @ np.asarray(solution, dtype=float)

    def solve_adjoint(self, params, residual_obs):
        """Solve the adjoint equation and return the adjoint field on x_grid."""
        raise NotImplementedError

    # -- shared linear-algebra caches ---------------------------------------
    def _build_observation_matrix(self):
        """Matrix H implementing linear interpolation at sensor positions."""
        x_grid = np.asarray(self.x_grid, dtype=float)
        x_obs = np.asarray(self.x_obs, dtype=float)
        n_obs = len(x_obs)
        H = np.zeros((n_obs, len(x_grid)), dtype=float)
        if len(x_grid) < 2:
            return H
        idx = np.searchsorted(x_grid, x_obs) - 1
        idx = np.clip(idx, 0, len(x_grid) - 2)
        dx = x_grid[idx + 1] - x_grid[idx]
        t = np.clip((x_obs - x_grid[idx]) / dx, 0.0, 1.0)
        rows = np.arange(n_obs)
        H[rows, idx] = 1.0 - t
        H[rows, idx + 1] = t
        self._obs_matrix = H

    _adjoint_slice = slice(1, -1)

    def _prepare_operator(self, alpha, beta, gamma):
        """Cache inverse operators of the fixed tridiagonal system."""
        self._op_inv = invert_tridiagonal(alpha, beta, gamma)
        self._op_inv_T = self._op_inv.T
        self._operator_coeffs = (alpha, beta, gamma)

    def _adjoint_source(self, residual_obs):
        """Apply the observation transpose and return reduced adjoint RHS.

        ``_adjoint_slice`` selects the grid nodes that are actual unknowns of
        the discretized operator (fixed Dirichlet boundary values are
        excluded).
        """
        g = self._obs_matrix.T @ np.asarray(residual_obs, dtype=float)
        g_reduced = g[self._adjoint_slice].copy()
        return g, g_reduced

    def _log_likelihood_gradient(self, params, residual_obs, sigma_n):
        """Analytical/adjoint gradient of the Gaussian log-likelihood."""
        raise NotImplementedError

    # -- data generation ----------------------------------------------------
    def _generate_data(self):
        rng = np.random.default_rng(self.seed)
        sol = self.solve(self.true_params)
        obs = self.observe(sol)
        self.signal_rms = float(np.sqrt(np.mean(obs**2)))
        if self.noise_sigma is None or self.noise_sigma <= 0:
            self.noisy_data = obs.copy()
        else:
            self.noisy_data = obs + rng.normal(0.0, self.noise_sigma, len(obs))
        self.true_solution = sol

    def regenerate_data(self, noise_sigma=None, snr=None):
        """Regenerate noisy data, either from an absolute sigma or an SNR."""
        if snr is not None:
            rms = self.signal_rms
            noise_sigma = rms / snr if rms > 0 else 1e-3
        self.noise_sigma = float(noise_sigma)
        self._generate_data()

    def set_observation_positions(self, x_obs):
        """Replace observation locations and rebuild the interpolation matrix."""
        self.x_obs = np.asarray(x_obs, dtype=float).copy()
        self.n_obs = len(self.x_obs)
        self._build_observation_matrix()

    def set_data(self, x_obs, noisy_data, noise_sigma):
        """Use an externally supplied dataset for this problem."""
        self.set_observation_positions(x_obs)
        self.noisy_data = np.asarray(noisy_data, dtype=float).copy()
        self.noise_sigma = float(noise_sigma)

    # -- likelihood / prior -------------------------------------------------
    def make_inference(self, prior_mean, prior_std):
        """Build a BayesianInference object for the given prior."""
        noise = GaussianNoiseModel(sigma=self.noise_sigma)
        previous = {"params": None, "ll": None, "obs": None}

        def evaluate(params):
            p = np.asarray(params, dtype=float)
            if previous["params"] is not None and np.array_equal(p, previous["params"]):
                return previous["ll"], previous["obs"]
            sol = self.solve(p)
            obs = self.observe(sol)
            ll = float(noise.log_likelihood(self.noisy_data, obs))
            previous["params"] = p.copy()
            previous["ll"] = ll
            previous["obs"] = obs
            return ll, obs

        def likelihood(params):
            return evaluate(params)[0]

        def likelihood_gradient(params):
            p = np.asarray(params, dtype=float)
            _, obs = evaluate(p)
            residual_obs = obs - self.noisy_data
            return self._log_likelihood_gradient(p, residual_obs,
                                                  noise.sigma)

        prior_mean = np.asarray(prior_mean, dtype=float)
        prior_std = np.asarray(prior_std, dtype=float)
        prior_cov = np.diag(prior_std**2)
        inv_var = 1.0 / np.maximum(prior_std**2, 1e-300)

        def prior(params):
            diff = np.asarray(params, dtype=float) - prior_mean
            return -0.5 * float(np.dot(diff * diff, inv_var))

        bayes = BayesianInference(
            likelihood=likelihood,
            prior=prior,
            prior_mean=prior_mean,
            prior_covariance=prior_cov,
            likelihood_gradient=likelihood_gradient,
        )
        return bayes, prior_mean, prior_cov

    # -- parameter bounds for optimization --------------------------------
    def param_bounds(self):
        """Optional list of ``(lower, upper)`` bounds; ``None`` = unbounded."""
        return [(None, None)] * len(self.true_params)

    # -- objective scan helper ----------------------------------------------
    def objective_slice(self, params_center, objective, index=0,
                        span=None, n_points=61):
        """1D scan of the objective around MAP for visualisation."""
        params_center = np.asarray(params_center, dtype=float)
        if span is None:
            span = max(0.5 * abs(params_center[index]), 0.05)

        values = np.linspace(params_center[index] - span,
                             params_center[index] + span, n_points)
        objs = np.zeros(n_points)
        p = params_center.copy()
        for k, val in enumerate(values):
            p[index] = val
            objs[k] = objective(p)
        return values, objs


class Poisson1DProblem(BaseProblem):
    model_type = "1D Poisson"
    param_names = ["α"]
    linear_in_parameters = True

    def _make_obs_positions(self):
        return np.linspace(0.1, 0.9, self.n_obs)

    def _setup(self, true_param):
        self.true_params = np.array([float(true_param)])
        self.x_grid = np.linspace(0.0, 1.0, self.n_space)
        self.dx = self.x_grid[1] - self.x_grid[0]
        n = self.n_space
        alpha = np.ones(n - 2)
        beta = -2.0 * np.ones(n - 2)
        gamma = np.ones(n - 2)
        self._prepare_operator(alpha, beta, gamma)
        self._sin_inner = np.sin(np.pi * self.x_grid[1:-1])
        self._sol_per_alpha = self._op_inv @ (-self.dx**2 * self._sin_inner)
        self._adjoint_slice = slice(1, -1)
        self.model = Poisson1D(alpha=float(true_param), u0=0.0,
                               n_space=self.n_space)

    def solve(self, params):
        u = np.zeros(self.n_space)
        u[1:-1] = float(params[0]) * self._sol_per_alpha
        return u

    def solve_adjoint(self, params, residual_obs):
        """Adjoint of the 1D Poisson operator: solve Delta lambda = g.

        The stored operator is ``dx^2 * Delta`` (Dirichlet both ends), so the
        reduced RHS is multiplied by ``dx^2``.
        """
        _, g_reduced = self._adjoint_source(residual_obs)
        lam = np.zeros(self.n_space)
        lam[1:-1] = self._op_inv_T @ (g_reduced * self.dx**2)
        return lam

    def _log_likelihood_gradient(self, params, residual_obs, sigma_n):
        _, g_reduced = self._adjoint_source(residual_obs)
        lam = self._op_inv_T @ g_reduced
        # Primal RHS b(α) = -dx² α sin(πx); d log L / dα = -λᵀ b'(α) / σ².
        b_prime = -self.dx**2 * self._sin_inner
        return np.array([-float(lam @ b_prime) / sigma_n**2])


class SphericalPoissonProblem(BaseProblem):
    model_type = "Spherical Poisson"
    param_names = ["Q"]
    linear_in_parameters = True

    A_INNER = 0.01
    A_OUTER = 0.1

    def _make_obs_positions(self):
        return np.linspace(0.02, 0.09, self.n_obs)

    def _setup(self, true_param):
        self.true_params = np.array([float(true_param)])
        self.x_grid = np.linspace(self.A_INNER, self.A_OUTER, self.n_space)
        self.dr = self.x_grid[1] - self.x_grid[0]
        alpha, beta, gamma = spherical_operator(self.x_grid)
        self._prepare_operator(alpha, beta, gamma)
        self._m_nodes = self.n_space - 1
        self._volume = 4.0 / 3.0 * np.pi * (self.A_OUTER**3 - self.A_INNER**3)
        self._sol_per_Q = self._op_inv @ (
            -np.ones(self._m_nodes) / self._volume
        )
        self._adjoint_slice = slice(0, -1)
        self.model = SphericalPoisson(Q=float(true_param),
                                      a=self.A_INNER, A=self.A_OUTER,
                                      n_space=self.n_space)

    def solve(self, params):
        u = np.zeros(self.n_space)
        u[:-1] = float(params[0]) * self._sol_per_Q
        return u

    def solve_adjoint(self, params, residual_obs):
        _, g_reduced = self._adjoint_source(residual_obs)
        lam = np.zeros(self.n_space)
        lam[:-1] = self._op_inv_T @ g_reduced
        return lam

    def _log_likelihood_gradient(self, params, residual_obs, sigma_n):
        _, g_reduced = self._adjoint_source(residual_obs)
        lam = self._op_inv_T @ g_reduced
        # Primal RHS b(Q) = -Q/V * 1; d log L / dQ = -λᵀ b'(Q) / σ².
        b_prime = -np.ones(self._m_nodes) / self._volume
        return np.array([-float(lam @ b_prime) / sigma_n**2])


class DensityModelProblem(BaseProblem):
    model_type = "Density Model"
    param_names = ["A", "r0", "σ"]

    A_INNER = 0.01
    A_OUTER = 0.1

    def __init__(self, true_param=1.0, noise_sigma=0.01, n_obs=20,
                 n_space=100, r0_true=0.05, sigma_true=0.02, seed=42):
        self.r0_true = r0_true
        self.sigma_true = sigma_true
        super().__init__(true_param=true_param, noise_sigma=noise_sigma,
                         n_obs=n_obs, n_space=n_space, seed=seed)

    def _make_obs_positions(self):
        return np.linspace(0.02, 0.09, self.n_obs)

    def _setup(self, true_param):
        self.true_params = np.array([float(true_param),
                                     float(self.r0_true),
                                     float(self.sigma_true)])
        self.x_grid = np.linspace(self.A_INNER, self.A_OUTER, self.n_space)
        self.dr = self.x_grid[1] - self.x_grid[0]
        alpha, beta, gamma = spherical_operator(self.x_grid)
        self._prepare_operator(alpha, beta, gamma)
        self._r_nodes = self.x_grid[:-1]
        self._adjoint_slice = slice(0, -1)
        self.model = DensityModel(A=float(true_param),
                                  r0=float(self.r0_true),
                                  sigma=float(self.sigma_true),
                                  a=self.A_INNER, A_outer=self.A_OUTER,
                                  n_space=self.n_space)

    def _density_terms(self, params):
        A = float(params[0])
        r0 = float(params[1])
        sigma = float(params[2])
        sig_sq = max(sigma * sigma, 1e-12)
        sigma_safe = sigma if abs(sigma) > 1e-6 else 1e-6
        diff = self._r_nodes - r0
        expo = np.exp(-(diff * diff) / (2.0 * sig_sq))
        rho = A * expo
        return A, r0, sigma, sigma_safe, sig_sq, diff, expo, rho

    def solve(self, params):
        _, _, _, _, _, _, _, rho = self._density_terms(params)
        u = np.zeros(self.n_space)
        u[:-1] = self._op_inv @ (-rho)
        return u

    def solve_adjoint(self, params, residual_obs):
        _, g_reduced = self._adjoint_source(residual_obs)
        lam = np.zeros(self.n_space)
        lam[:-1] = self._op_inv_T @ g_reduced
        return lam

    def _log_likelihood_gradient(self, params, residual_obs, sigma_n):
        _, g_reduced = self._adjoint_source(residual_obs)
        lam = self._op_inv_T @ g_reduced
        _, _, _, sigma_safe, sig_sq, diff, expo, rho = self._density_terms(params)
        # Primal RHS b(θ) = -ρ(θ).  With Aᵀλ = Hᵀr, d log L/dθ = λᵀ∂ρ/∂θ / σ².
        drho_dA = expo
        drho_dr0 = rho * diff / sig_sq
        drho_dsigma = rho * diff**2 / (sigma_safe**3)
        return np.array([
            float(lam @ drho_dA),
            float(lam @ drho_dr0),
            float(lam @ drho_dsigma),
        ]) / sigma_n**2

    def param_bounds(self):
        # Amplitude positive, density centre inside the shell, width positive.
        return [
            (0.0, None),
            (self.A_INNER, self.A_OUTER),
            (1e-4, self.A_OUTER),
        ]


# ---------------------------------------------------------------------------
# Defaults for model comparison (aligned with the GUI configuration)
# ---------------------------------------------------------------------------

DEFAULT_TRUE_PARAMS = {
    "1D Poisson": 2.0,
    "Spherical Poisson": 1.0,
    "Density Model": 2.0,
}

DEFAULT_PRIOR_CONFIGS = {
    "1D Poisson": {
        "mean": np.array([1.0]),
        "std": np.array([1.0]),
        "init": np.array([1.0]),
    },
    "Spherical Poisson": {
        "mean": np.array([0.5]),
        "std": np.array([1.0]),
        "init": np.array([0.5]),
    },
    "Density Model": {
        "mean": np.array([1.0, 0.05, 0.02]),
        "std": np.array([1.0, 0.01, 0.005]),
        "init": np.array([1.0, 0.05, 0.02]),
    },
}


# ---------------------------------------------------------------------------
# Marginal likelihood helpers
# ---------------------------------------------------------------------------

def gaussian_logpdf(x, mean, covariance):
    """Normalized multivariate-Gaussian log density."""
    x = np.asarray(x, dtype=float)
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    d = len(mean)
    diff = x - mean
    sign, logdet = np.linalg.slogdet(covariance)
    if sign <= 0:
        raise ValueError("Gaussian covariance must be positive definite")
    quad = float(diff @ np.linalg.solve(covariance, diff))
    return -0.5 * (d * np.log(2.0 * np.pi) + logdet + quad)


def linear_observation_jacobian(problem):
    """Observation-space Jacobian for a parameter-linear problem.

    Only valid for problems that declare ``linear_in_parameters = True``
    (the 1D and spherical Poisson problems here).
    """
    if not getattr(problem, "linear_in_parameters", False):
        raise ValueError(
            f"{getattr(problem, 'model_type', 'problem')} is not declared "
            "linear in its parameters"
        )
    d = len(problem.true_params)
    columns = []
    for j in range(d):
        basis = np.zeros(d, dtype=float)
        basis[j] = 1.0
        columns.append(np.asarray(problem.observe(problem.solve(basis)),
                                  dtype=float))
    return np.column_stack(columns)


def exact_log_marginal_likelihood(problem, prior_mean, prior_std):
    """Exact log marginal likelihood for a linear-Gaussian problem.

    For ``y = J theta + eps`` with ``theta ~ N(mu0, C0)`` and
    ``eps ~ N(0, sigma_n^2 I)`` the marginal distribution is
    ``N(J mu0, sigma_n^2 I + J C0 J^T)``.
    """
    jacobian = linear_observation_jacobian(problem)
    prior_mean = np.asarray(prior_mean, dtype=float)
    prior_std = np.asarray(prior_std, dtype=float)
    prior_cov = np.diag(prior_std**2)
    data = np.asarray(problem.noisy_data, dtype=float)
    n = len(data)
    sigma_n = float(problem.noise_sigma)

    mean_y = jacobian @ prior_mean
    cov_y = sigma_n**2 * np.eye(n) + jacobian @ prior_cov @ jacobian.T
    sign, logdet = np.linalg.slogdet(cov_y)
    if sign <= 0:
        raise ValueError("Marginal covariance is not positive definite")
    residual = data - mean_y
    quad = float(residual @ np.linalg.solve(cov_y, residual))
    log_ml = (
        -0.5 * n * np.log(2.0 * np.pi)
        - 0.5 * logdet
        - 0.5 * quad
    )
    return {
        "log_marginal_likelihood": float(log_ml),
        "method": "exact-linear-gaussian",
    }


def laplace_log_marginal_likelihood(state):
    """Laplace approximation to the log marginal likelihood.

    Uses the MAP likelihood, the *normalized* Gaussian prior density at MAP,
    and the posterior covariance from the negative-log-posterior Hessian.
    """
    problem = state["problem"]
    params_map = np.asarray(state["params_map"], dtype=float)
    hessian = np.asarray(state["hessian"], dtype=float)
    d = len(params_map)

    log_bfl = float(state["bayes"].likelihood(params_map))
    prior_cov = state.get("prior_cov", None)
    if prior_cov is None:
        prior_std = np.asarray(state["prior_std"], dtype=float)
        prior_cov = np.diag(prior_std**2)
    log_prior = gaussian_logpdf(
        params_map, state["prior_mean"], prior_cov
    )

    # Accept tiny numerical asymmetry from finite-difference Hessians.
    hessian = 0.5 * (hessian + hessian.T)
    sign, logdet_h = np.linalg.slogdet(hessian)
    if sign <= 0:
        raise ValueError(
            "Laplace approximation requires a positive-definite Hessian"
        )
    log_volume = 0.5 * d * np.log(2.0 * np.pi) - 0.5 * logdet_h
    log_occam = log_prior + log_volume
    log_ml = log_bfl + log_occam

    return {
        "log_marginal_likelihood": float(log_ml),
        "log_best_fit_likelihood": float(log_bfl),
        "log_prior_at_map": float(log_prior),
        "log_occam_factor": float(log_occam),
        "logdet_hessian": float(logdet_h),
        "method": "laplace",
    }


def compute_log_marginal_likelihood(state):
    """Compute and decompose the log marginal likelihood for a state."""
    problem = state["problem"]
    if getattr(problem, "linear_in_parameters", False):
        result = exact_log_marginal_likelihood(
            problem, state["prior_mean"], state["prior_std"]
        )
        log_bfl = float(state["bayes"].likelihood(state["params_map"]))
        prior_cov = state.get("prior_cov", None)
        if prior_cov is None:
            prior_std = np.asarray(state["prior_std"], dtype=float)
            prior_cov = np.diag(prior_std**2)
        log_prior = gaussian_logpdf(
            state["params_map"], state["prior_mean"], prior_cov
        )
        result["log_best_fit_likelihood"] = log_bfl
        result["log_prior_at_map"] = float(log_prior)
        result["log_occam_factor"] = float(
            result["log_marginal_likelihood"] - log_bfl
        )
        return result
    return laplace_log_marginal_likelihood(state)


# ---------------------------------------------------------------------------
# High-level inference steps
# ---------------------------------------------------------------------------

def make_problem(model_type, true_param=2.0, snr=100.0, n_obs=20,
                 n_space=100, r0=0.05, sigma=0.02):
    """Create a problem and set its noise level from a signal-to-noise ratio."""
    if model_type == "1D Poisson":
        prob = Poisson1DProblem(true_param=true_param, noise_sigma=0.0,
                                n_obs=n_obs, n_space=n_space)
    elif model_type == "Spherical Poisson":
        prob = SphericalPoissonProblem(true_param=true_param, noise_sigma=0.0,
                                       n_obs=n_obs, n_space=n_space)
    elif model_type == "Density Model":
        prob = DensityModelProblem(true_param=true_param, noise_sigma=0.0,
                                   n_obs=n_obs, n_space=n_space,
                                   r0_true=r0, sigma_true=sigma)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    prob.regenerate_data(snr=snr)
    return prob


def default_init_params(problem):
    """Reasonable initial guess for a problem."""
    if len(problem.true_params) == 1:
        # Start at half the true value (if positive) - a common setup.
        val = problem.true_params[0]
        return np.array([0.5 * val if val > 0 else 1.0])
    # Density model: keep r0 and sigma at truth, half the amplitude.
    p = problem.true_params.copy()
    p[0] = 0.5 * p[0] if p[0] > 0 else 1.0
    return p


def _scaled_minimize(objective, gradient, initial_params, scale, bounds=None,
                     max_iterations=100, tolerance=1e-6):
    """Minimize ``objective`` in scaled coordinates ``u = params / scale``.

    Problems whose parameters live on very different scales (e.g. amplitudes
    of order 1 and widths of order 0.02) are badly conditioned for a plain
    unit-Hessian BFGS.  Optimizing in scaled coordinates plus optional box
    bounds makes the inference robust.  Uses scipy's L-BFGS-B when available
    and falls back to the framework's own BFGS implementation otherwise.

    Returns an ``opt_result`` dictionary with the same keys used by
    ``BFGSOptimizer.optimize`` plus ``method``/``message``.
    """
    initial_params = np.asarray(initial_params, dtype=float)
    scale = np.asarray(scale, dtype=float)
    scale = np.where(np.isfinite(scale) & (np.abs(scale) > 1e-12),
                     np.abs(scale), 1.0)
    bounds = bounds if bounds is not None else [(None, None)] * len(initial_params)

    def _scaled_bound(b, s, which):
        val = b[which]
        if val is None:
            return None
        return float(val) / s

    u0 = initial_params / scale
    lb = np.array([_scaled_bound(b, s, 0) if b[0] is not None else -np.inf
                   for b, s in zip(bounds, scale)], dtype=float)
    ub = np.array([_scaled_bound(b, s, 1) if b[1] is not None else np.inf
                   for b, s in zip(bounds, scale)], dtype=float)
    u0 = np.clip(u0, lb, ub)

    # Cache the last full (objective, gradient) pair.  L-BFGS-B routine
    # requests the function and gradient at the same point, and callbacks
    # report the point that was just evaluated; caching avoids repeating the
    # primal/adjoint solves for those duplicate requests.
    last_eval = {"u": None, "f": None, "g": None}

    def evaluate_u(u):
        u = np.asarray(u, dtype=float)
        if last_eval["u"] is not None and np.array_equal(u, last_eval["u"]):
            return last_eval["f"], last_eval["g"]
        p = u * scale
        f = float(objective(p))
        g = scale * np.asarray(gradient(p), dtype=float)
        last_eval["u"] = u.copy()
        last_eval["f"] = f
        last_eval["g"] = g
        return f, g

    def objective_u(u):
        return evaluate_u(u)[0]

    def gradient_u(u):
        return evaluate_u(u)[1]

    f0, g0 = evaluate_u(u0)
    hist_p = [u0 * scale]
    hist_f = [f0]
    hist_g = [g0]

    if _scipy_minimize is not None:
        bounds_u = [(None if b[0] is None else float(b[0]) / s,
                     None if b[1] is None else float(b[1]) / s)
                    for b, s in zip(bounds, scale)]

        def callback(uk):
            uk = np.asarray(uk, dtype=float)
            fk, gk = evaluate_u(uk)
            hist_p.append(uk * scale)
            hist_f.append(fk)
            hist_g.append(gk)

        res = _scipy_minimize(
            objective_u, u0, jac=gradient_u, method='L-BFGS-B',
            bounds=bounds_u, callback=callback,
            options={'maxiter': int(max_iterations), 'ftol': 1e-14,
                     'gtol': float(tolerance), 'maxls': 50},
        )
        u_final = np.asarray(res.x, dtype=float)
        params = u_final * scale
        if np.linalg.norm(params - hist_p[-1]) > 1e-12:
            f_final, g_final = evaluate_u(u_final)
            hist_p.append(params.copy())
            hist_f.append(f_final)
            hist_g.append(g_final)

        _, g_final = evaluate_u(u_final)
        grad_u_norm = float(np.linalg.norm(g_final))
        converged = bool(res.success) or grad_u_norm < max(tolerance, 1e-4)
        return {
            'params': params,
            'history': {
                'parameters': hist_p,
                'objectives': hist_f,
                'gradients': hist_g,
                'hessian': [],
            },
            'converged': converged,
            'iterations': int(getattr(res, 'nit', len(hist_p) - 1)),
            'message': str(getattr(res, 'message', '')),
            'method': 'L-BFGS-B (scaled)',
        }

    # Fallback: the framework's own BFGS in scaled coordinates
    def objective_u_fallback(u):
        return objective(np.asarray(u, dtype=float) * scale)

    def gradient_u_fallback(u):
        p = np.asarray(u, dtype=float) * scale
        return scale * gradient(p)

    optimizer = BFGSOptimizer(max_iterations=max_iterations,
                              tolerance=tolerance,
                              line_search_method='wolfe')
    res = optimizer.optimize(objective_u_fallback, gradient_u_fallback, u0)
    hist = res['history']
    return {
        'params': np.asarray(res['params'], dtype=float) * scale,
        'history': {
            'parameters': [np.asarray(p, dtype=float) * scale
                           for p in hist['parameters']],
            'objectives': list(hist['objectives']),
            'gradients': [scale * np.asarray(g, dtype=float)
                          for g in hist['gradients']],
            'hessian': hist.get('hessian', []),
        },
        'converged': bool(res['converged']),
        'iterations': int(res['iterations']),
        'message': '',
        'method': 'BFGS (scaled)',
    }


def optimize_problem(problem, init_params=None, prior_mean=None,
                     prior_std=None, max_iterations=100, tolerance=1e-6):
    """Run BFGS optimization and compute posterior quantities at MAP."""
    t_start = time.perf_counter()
    if init_params is None:
        init_params = default_init_params(problem)
    init_params = np.asarray(init_params, dtype=float)

    if prior_mean is None:
        prior_mean = np.zeros_like(problem.true_params) + 1.0
    if prior_std is None:
        prior_std = np.ones_like(problem.true_params)
    prior_mean = np.asarray(prior_mean, dtype=float)
    prior_std = np.asarray(prior_std, dtype=float)

    bayes, prior_mean, prior_cov = problem.make_inference(prior_mean, prior_std)

    objective = lambda p: -bayes.log_posterior(p)
    gradient = lambda p: -bayes.gradient_log_posterior(p)

    opt_result = _scaled_minimize(
        objective=objective,
        gradient=gradient,
        initial_params=init_params,
        scale=prior_std,
        bounds=problem.param_bounds(),
        max_iterations=max_iterations,
        tolerance=tolerance,
    )

    params_map = np.asarray(opt_result['params'], dtype=float)
    map_solution = problem.solve(params_map)
    map_obs = problem.observe(map_solution)
    residual_obs = map_obs - problem.noisy_data  # model - data

    # Adjoint field at MAP
    adjoint_field = problem.solve_adjoint(params_map, residual_obs)

    # Hessian at MAP and objective slice for diagnostics
    hessian = numerical_hessian(objective, params_map)
    slice_values, slice_objs = problem.objective_slice(params_map, objective)

    history = opt_result['history']
    obj_history = np.array(history['objectives'], dtype=float)
    param_history = np.array([np.asarray(p, dtype=float)
                              for p in history['parameters']])
    grad_history = np.array([np.asarray(g, dtype=float)
                             for g in history['gradients']])

    state = {
        'problem': problem,
        'bayes': bayes,
        'prior_mean': prior_mean,
        'prior_std': prior_std,
        'prior_cov': prior_cov,
        'objective': objective,
        'gradient': gradient,
        'opt_result': opt_result,
        'params_map': params_map,
        'map_solution': map_solution,
        'map_obs': map_obs,
        'residual_obs': residual_obs,
        'adjoint_field': adjoint_field,
        'hessian': hessian,
        'slice_values': slice_values,
        'slice_objs': slice_objs,
        'obj_history': obj_history,
        'param_history': param_history,
        'grad_history': grad_history,
        'converged': bool(opt_result['converged']),
        'iterations': int(opt_result['iterations']),
        'pca_samples': None,
        'mcmc_samples': None,
        'mcmc_acceptance': None,
        'timings': {'optimization': time.perf_counter() - t_start},
    }

    ml_info = compute_log_marginal_likelihood(state)
    log_ml = float(ml_info["log_marginal_likelihood"])
    state.update({
        'log_marginal_likelihood': log_ml,
        'marginal_likelihood': (float(np.exp(log_ml))
                                if log_ml < 709.0 else float("inf")),
        'marginal_likelihood_method': ml_info["method"],
        'log_best_fit_likelihood': float(
            ml_info['log_best_fit_likelihood']
        ),
        'log_occam_factor': float(ml_info['log_occam_factor']),
        'marginal_likelihood_details': ml_info,
    })
    return state


def _record_timing(state, key, elapsed):
    timings = state.setdefault('timings', {})
    timings[key] = float(elapsed)


def run_pca_sampling(state, n_samples=200):
    """Draw PCA posterior samples at the MAP."""
    t_start = time.perf_counter()
    problem = state['problem']
    params_map = state['params_map']
    hessian = state['hessian']
    d = len(params_map)

    sampler = PCASampler(n_components=d, n_samples=n_samples)
    samples = sampler.sample(params=params_map, hessian=hessian,
                             n_components=d)
    state['pca_samples'] = samples
    _record_timing(state, 'pca', time.perf_counter() - t_start)
    return samples


def run_mcmc_sampling(state, n_samples=1000, burn_in=200, mcmc_std=0.05):
    """Draw Metropolis-Hastings MCMC samples from the posterior."""
    t_start = time.perf_counter()
    problem = state['problem']
    params_map = state['params_map']
    bayes = state['bayes']
    hessian = state['hessian']
    d = len(params_map)

    # Proposal covariance from the Laplace approximation
    proposal_cov = None
    try:
        eigvals, eigvecs = np.linalg.eigh(hessian)
        eigvals = np.maximum(eigvals, 1e-8)
        cov = eigvecs @ np.diag(1.0 / eigvals) @ eigvecs.T
        proposal_cov = cov * (2.38**2 / d)
    except np.linalg.LinAlgError:
        proposal_cov = None

    sampler = MCMCSampler(n_samples=n_samples, burn_in=burn_in,
                          proposal_std=mcmc_std,
                          proposal_cov=proposal_cov)
    samples = sampler.sample(bayes.log_posterior, params_map)
    state['mcmc_samples'] = samples
    state['mcmc_acceptance'] = float(sampler.acceptance_rate)
    _record_timing(state, 'mcmc', time.perf_counter() - t_start)
    return samples


def run_inference(problem, init_params=None, prior_mean=None, prior_std=None,
                  n_pca_samples=200, n_mcmc_samples=1000,
                  n_mcmc_burn=200, mcmc_std=0.05,
                  max_iterations=100, tolerance=1e-6):
    """Run BFGS optimization + PCA sampling + MCMC on a problem."""
    t_start = time.perf_counter()
    state = optimize_problem(problem, init_params=init_params,
                             prior_mean=prior_mean, prior_std=prior_std,
                             max_iterations=max_iterations,
                             tolerance=tolerance)
    if n_pca_samples > 0:
        run_pca_sampling(state, n_samples=n_pca_samples)
    if n_mcmc_samples > 0:
        run_mcmc_sampling(state, n_samples=n_mcmc_samples,
                          burn_in=n_mcmc_burn, mcmc_std=mcmc_std)
    _record_timing(state, 'full', time.perf_counter() - t_start)
    return state


# ---------------------------------------------------------------------------
# Model comparison helpers
# ---------------------------------------------------------------------------


def _resolve_prior_spec(model_type, priors=None):
    """Resolve prior mean/std/init for one candidate model."""
    if priors is not None and model_type in priors:
        spec = priors[model_type]
        if isinstance(spec, dict):
            mean = np.asarray(spec["mean"], dtype=float)
            std = np.asarray(spec["std"], dtype=float)
            init = spec.get("init", None)
        else:
            mean = np.asarray(spec[0], dtype=float)
            std = np.asarray(spec[1], dtype=float)
            init = spec[2] if len(spec) > 2 else None
    elif model_type in DEFAULT_PRIOR_CONFIGS:
        cfg = DEFAULT_PRIOR_CONFIGS[model_type]
        mean = np.asarray(cfg["mean"], dtype=float)
        std = np.asarray(cfg["std"], dtype=float)
        init = np.asarray(cfg["init"], dtype=float)
    else:
        raise ValueError(f"No prior configuration for model {model_type!r}")

    if init is not None:
        init = np.asarray(init, dtype=float)
    return mean, std, init


def _validate_shared_dataset(items):
    """Candidate problems must share the same observations and data."""
    if not items:
        raise ValueError("At least one problem is required")
    ref_name, ref = items[0]
    ref_obs = np.asarray(ref.x_obs, dtype=float)
    ref_data = np.asarray(ref.noisy_data, dtype=float)
    ref_sigma = float(ref.noise_sigma)
    for name, problem in items[1:]:
        if not np.array_equal(np.asarray(problem.x_obs, dtype=float), ref_obs):
            raise ValueError(
                f"{name!r} has different observation positions from "
                f"{ref_name!r}; model comparison requires a common design"
            )
        if not np.allclose(np.asarray(problem.noisy_data, dtype=float),
                           ref_data, rtol=0.0, atol=1e-12):
            raise ValueError(
                f"{name!r} has different data from {ref_name!r}"
            )
        if not np.isclose(float(problem.noise_sigma), ref_sigma,
                          rtol=0.0, atol=1e-15):
            raise ValueError(
                f"{name!r} has different noise level from {ref_name!r}"
            )


def make_comparison_problems(true_model, true_param=None,
                            candidate_models=None, x_obs=None,
                            snr=100.0, n_obs=20, n_space=100,
                            r0=0.05, sigma=0.02, seed=42):
    """Create candidate problems that share one synthetic dataset.

    The shared design is chosen (by default) to lie in the common support of
    the 1D and spherical domains.  Each candidate is fitted to the *same*
    observations, so the resulting marginal likelihoods are comparable.
    """
    if true_model not in DEFAULT_TRUE_PARAMS:
        raise ValueError(f"Unknown true model: {true_model!r}")
    if candidate_models is None:
        candidate_models = list(DEFAULT_TRUE_PARAMS)
    if true_param is None:
        true_param = DEFAULT_TRUE_PARAMS[true_model]
    if x_obs is None:
        x_obs = np.linspace(0.02, 0.09, n_obs)
    x_obs = np.asarray(x_obs, dtype=float)
    n_obs = len(x_obs)

    true_problem = make_problem(
        true_model, true_param=true_param, snr=snr,
        n_obs=n_obs, n_space=n_space, r0=r0, sigma=sigma
    )
    true_problem.seed = int(seed)
    true_problem.set_observation_positions(x_obs)
    true_problem.regenerate_data(snr=snr)

    shared_x = true_problem.x_obs.copy()
    shared_y = true_problem.noisy_data.copy()
    shared_sigma = float(true_problem.noise_sigma)

    problems = {}
    for model_type in candidate_models:
        model_true_param = (
            true_param if model_type == true_model
            else DEFAULT_TRUE_PARAMS[model_type]
        )
        problem = make_problem(
            model_type, true_param=model_true_param, snr=snr,
            n_obs=n_obs, n_space=n_space, r0=r0, sigma=sigma
        )
        problem.set_data(shared_x, shared_y, shared_sigma)
        problems[model_type] = problem
    return problems


def compare_models(problems, priors=None, model_priors=None,
                   init_params=None, max_iterations=200, tolerance=1e-6):
    """Fit and rank candidate models by marginal likelihood.

    Parameters
    ----------
    problems:
        Mapping or iterable of ``(name, problem)`` pairs.  All problems must
        share the same observation positions and data.
    priors:
        Optional mapping ``model_name -> (mean, std)`` or
        ``model_name -> {"mean": ..., "std": ..., "init": ...}``.
    model_priors:
        Optional mapping of model prior probabilities.  Missing entries are
        treated as zero; if omitted, all models receive equal prior weight.
    init_params:
        Optional mapping ``model_name -> initial parameter vector``.

    Returns
    -------
    list of dict
        Results sorted by posterior model probability.  Each result contains
        the ranked model, log marginal likelihood, marginal likelihood, best
        fit likelihood, Occam factor, MAP parameters and the full inference
        state.
    """
    if isinstance(problems, dict):
        items = list(problems.items())
    else:
        items = []
        for i, problem in enumerate(problems):
            name = getattr(problem, "model_type", f"model_{i}")
            items.append((name, problem))
    _validate_shared_dataset(items)

    names = [name for name, _ in items]
    if model_priors is None:
        prior_probs = np.ones(len(names), dtype=float) / len(names)
    else:
        prior_probs = np.asarray(
            [float(model_priors.get(name, 0.0)) for name in names],
            dtype=float,
        )
        if np.any(prior_probs < 0) or prior_probs.sum() <= 0:
            raise ValueError("Model priors must be non-negative with positive sum")
        prior_probs = prior_probs / prior_probs.sum()

    results = []
    for (name, problem), model_prior in zip(items, prior_probs):
        mean, std, default_init = _resolve_prior_spec(name, priors)
        if init_params is not None and name in init_params:
            init = np.asarray(init_params[name], dtype=float)
        else:
            init = default_init if default_init is not None else None

        state = optimize_problem(
            problem,
            init_params=init,
            prior_mean=mean,
            prior_std=std,
            max_iterations=max_iterations,
            tolerance=tolerance,
        )
        results.append({
            "model": name,
            "log_marginal_likelihood": float(
                state["log_marginal_likelihood"]
            ),
            "marginal_likelihood": float(state["marginal_likelihood"]),
            "log_best_fit_likelihood": float(
                state["log_best_fit_likelihood"]
            ),
            "log_occam_factor": float(state["log_occam_factor"]),
            "marginal_likelihood_method": state[
                "marginal_likelihood_method"
            ],
            "prior_probability": float(model_prior),
            "log_model_prior": (
                -np.inf if model_prior <= 0
                else float(np.log(model_prior))
            ),
            "params_map": np.asarray(state["params_map"], dtype=float),
            "state": state,
        })

    log_unnorm = np.asarray([
        r["log_marginal_likelihood"] + r["log_model_prior"]
        for r in results
    ], dtype=float)
    finite = np.isfinite(log_unnorm)
    if not np.any(finite):
        raise ValueError("No finite marginal likelihoods for model comparison")
    max_log = np.max(log_unnorm[finite])
    unnorm = np.where(finite, np.exp(log_unnorm - max_log), 0.0)
    total = unnorm.sum()
    posterior = unnorm / total
    for result, value in zip(results, posterior):
        result["posterior_probability"] = float(value)

    results.sort(
        key=lambda r: (-r["posterior_probability"],
                      -r["log_marginal_likelihood"])
    )
    for rank, result in enumerate(results, 1):
        result["rank"] = rank
    return results
