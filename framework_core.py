"""
Generic Bayesian Adjoint-based Optimization Framework

This provides a unified interface for any differential equation model.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Callable, Tuple, Optional, List, Dict, Union


# ---------------------------------------------------------------------------
# Shared tridiagonal linear-algebra helpers
# ---------------------------------------------------------------------------
# Keeping one implementation avoids subtle off-by-one sub-diagonal bugs in
# each model.  Convention: for a system of size ``n``, ``a[i]`` is the
# sub-diagonal entry in row ``i`` (``a[0]`` is unused), ``b`` the diagonal,
# ``c`` the super-diagonal (``c[-1]`` unused) and the right-hand side is
# ``rhs``.

def tridiagonal_solve(a, b, c, rhs) -> np.ndarray:
    """Solve a tridiagonal system with the Thomas algorithm."""
    n = len(rhs)
    c_prime = np.zeros(n, dtype=float)
    d_prime = np.zeros(n, dtype=float)

    c_prime[0] = c[0] / b[0]
    d_prime[0] = rhs[0] / b[0]
    for i in range(1, n):
        denom = b[i] - a[i] * c_prime[i - 1]
        c_prime[i] = c[i] / denom
        d_prime[i] = (rhs[i] - a[i] * d_prime[i - 1]) / denom

    x = np.zeros(n, dtype=float)
    x[-1] = d_prime[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_prime[i] - c_prime[i] * x[i + 1]
    return x


def tridiagonal_matrix(a, b, c) -> np.ndarray:
    """Dense matrix for the tridiagonal system defined by ``a, b, c``."""
    n = len(b)
    mat = np.diag(np.asarray(b, dtype=float))
    if n > 1:
        rows = np.arange(1, n)
        mat[rows, rows - 1] = np.asarray(a, dtype=float)[1:]
        cols = np.arange(n - 1)
        mat[cols, cols + 1] = np.asarray(c, dtype=float)[:-1]
    return mat


def invert_tridiagonal(a, b, c) -> np.ndarray:
    """Return the inverse of a tridiagonal operator.

    The models in this project are small (typically ``n_space ~ 100``) and
    reuse the same spatial operator for every objective / gradient / MCMC
    call.  Caching the inverse makes each forward or adjoint solve a single
    matrix-vector product instead of rebuilding and factoring the operator.
    """
    return np.linalg.inv(tridiagonal_matrix(a, b, c))


def spherical_radial_operator(r) -> tuple:
    """Finite-difference radial spherical Laplacian on a uniform grid.

    Approximates ``Delta f = (1/r^2) d/dr (r^2 df/dr)`` on the nodes
    ``r[0], ..., r[-2]``.  The inner boundary at ``r[0] = a`` uses a ghost
    point with ``f'(a) = 0`` (``f_{-1} = f_1``), which is second-order
    accurate.  The outer node ``r[-1] = A`` is eliminated through the
    Dirichlet condition ``f(A) = 0``.

    Returns ``(alpha, beta, gamma)`` for the tridiagonal system of size
    ``n - 1`` where ``n = len(r)``.  ``alpha[0]`` is unused, matching
    :func:`tridiagonal_solve` / :func:`tridiagonal_matrix`.
    """
    r = np.asarray(r, dtype=float)
    n = len(r)
    if n < 3:
        raise ValueError("radial grid needs at least 3 nodes")
    h = r[1] - r[0]
    m = n - 1  # unknowns: nodes r[0] .. r[-2]; outer r[-1] is Dirichlet 0

    alpha = np.zeros(m, dtype=float)
    beta = np.zeros(m, dtype=float)
    gamma = np.zeros(m, dtype=float)

    # Inner boundary node: ghost point at r[0] - h with f_{-1} = f_1.
    r_minus = r[0] - 0.5 * h
    r_plus = r[0] + 0.5 * h
    scale0 = 1.0 / (r[0] * r[0] * h * h)
    diag0 = -(r_plus * r_plus + r_minus * r_minus) * scale0
    beta[0] = diag0
    gamma[0] = -diag0

    # Interior rows i = 1 .. n-2.
    r_inner = r[1:-1]
    r_half_minus = 0.5 * (r[:-2] + r[1:-1])
    r_half_plus = 0.5 * (r[1:-1] + r[2:])
    scale = 1.0 / (r_inner * r_inner * h * h)
    alpha[1:] = r_half_minus * r_half_minus * scale
    beta[1:] = -(r_half_plus * r_half_plus +
                 r_half_minus * r_half_minus) * scale
    gamma[1:] = r_half_plus * r_half_plus * scale
    # gamma[-1] multiplies the Dirichlet boundary value 0 and is unused by
    # tridiagonal_matrix/solve, but keep it for completeness.
    return alpha, beta, gamma


class ModelInterface(ABC):
    """Abstract base class for any forward model."""
    
    @abstractmethod
    def solve_primal(self, params: np.ndarray, 
                     space: np.ndarray = None,
                     **kwargs) -> np.ndarray:
        """
        Solve the forward (primal) problem.
        
        Args:
            params: Model parameters to infer
            space: Spatial/temporal discretization grid
            **kwargs: Additional model-specific arguments
            
        Returns:
            Solution field(s) as numpy array
        """
        pass
    
    @abstractmethod
    def adjoint_equation(self, residual: np.ndarray, 
                         space: np.ndarray = None,
                         **kwargs) -> Tuple[str, str]:
        """
        Define the adjoint PDE.
        
        Args:
            residual: Forward residual (data - model)
            space: Spatial/temporal discretization grid
            **kwargs: Additional model-specific arguments
            
        Returns:
            Tuple of (adjoint_equation, adjoint_bc)
        """
        pass
    
    @abstractmethod
    def compute_data_residual(self, data: np.ndarray, 
                              model_solution: np.ndarray) -> np.ndarray:
        """
        Compute the residual between observed data and model prediction.
        
        Args:
            data: Observed data
            model_solution: Model prediction
            
        Returns:
            Residual array
        """
        pass


class GaussianNoiseModel:
    """
    Gaussian noise model for data observations.
    
    Assumes data = model + ε, ε ~ N(0, σ²I)
    """
    
    def __init__(self, sigma: float = 1.0):
        """
        Args:
            sigma: Noise standard deviation
        """
        self.sigma = sigma
    
    def log_likelihood(self, data: np.ndarray, 
                       model_solution: np.ndarray) -> float:
        """
        Compute log-likelihood: log p(data | model_solution)
        
        Returns:
            Log-likelihood value
        """
        residual = self.compute_data_residual(data, model_solution)
        n = len(data)
        log_lik = -0.5 * n * np.log(2 * np.pi * self.sigma**2)
        log_lik -= 0.5 / self.sigma**2 * np.sum(residual**2)
        return log_lik
    
    def compute_data_residual(self, data: np.ndarray,
                              model_solution: np.ndarray) -> np.ndarray:
        """
        Compute residual between data and model solution.
        
        Args:
            data: Observed data
            model_solution: Model prediction
            
        Returns:
            Residual array
        """
        return data - model_solution
    
    def gradient_log_likelihood(self, data: np.ndarray,
                                model_solution: np.ndarray) -> np.ndarray:
        """
        Gradient of log-likelihood w.r.t. model solution.
        
        Returns:
            Gradient array
        """
        residual = self.compute_data_residual(data, model_solution)
        grad = -residual / self.sigma**2
        return grad


class BayesianInference:
    """
    Bayesian inference framework combining likelihood + prior.
    
    Posterior: p(params | data) ∝ p(data | params) × p(params)
    Objective: -log p(params | data) = -log_likelihood - log_prior
    """
    
    def __init__(self, likelihood, prior, 
                 prior_mean: np.ndarray = None,
                 prior_covariance: np.ndarray = None,
                 regularization_strength: float = 1.0,
                 likelihood_gradient: Callable = None):
        """
        Args:
            likelihood: Log-likelihood function f(params)
            prior: Log-prior function g(params)
            prior_mean: Prior mean μ₀
            prior_covariance: Prior covariance Σ₀
            regularization_strength: Strength of prior regularization
            likelihood_gradient: Optional analytical/adjoint gradient of the
                log-likelihood.  When omitted, a finite-difference fallback is
                used so existing likelihood-only callers still work.
        """
        self.likelihood = likelihood
        self.prior = prior
        self.prior_mean = (None if prior_mean is None
                           else np.asarray(prior_mean, dtype=float))
        self.prior_covariance = (None if prior_covariance is None
                                 else np.asarray(prior_covariance, dtype=float))
        self.regularization_strength = regularization_strength
        self.likelihood_gradient = likelihood_gradient
        self._prior_precision = None
        if self.prior_mean is not None and self.prior_covariance is not None:
            try:
                self._prior_precision = np.linalg.inv(self.prior_covariance)
            except np.linalg.LinAlgError:
                self._prior_precision = None

    def log_posterior(self, params: np.ndarray) -> float:
        """
        Log-posterior: log p(params | data)
        
        Returns:
            Log-posterior value
        """
        ll = self.likelihood(params)
        lp = self.prior(params)
        return ll + lp
    
    def gradient_log_posterior(self, params: np.ndarray) -> np.ndarray:
        """
        Gradient of log-posterior w.r.t. params.
        
        Returns:
            Gradient array
        """
        grad_ll = self.gradient_likelihood(params)
        grad_lp = self.gradient_prior(params)
        return grad_ll + grad_lp
    
    def gradient_likelihood(self, params: np.ndarray) -> np.ndarray:
        """
        Gradient of log-likelihood w.r.t. params.
        
        Returns:
            Gradient array
        """
        if self.likelihood_gradient is not None:
            return np.asarray(self.likelihood_gradient(params), dtype=float)
        return np.array([self.gradient_likelihood_scalar(params, i) 
                         for i in range(len(params))])
    
    def gradient_likelihood_scalar(self, params: np.ndarray, i: int) -> float:
        """
        Finite difference approximation of gradient component i.
        
        Args:
            params: Current parameters
            i: Component index
            
        Returns:
            Gradient component
        """
        eps = 1e-6
        params_plus = params.copy()
        params_plus[i] += eps
        params_minus = params.copy()
        params_minus[i] -= eps
        
        ll_plus = self.likelihood(params_plus)
        ll_minus = self.likelihood(params_minus)
        grad = (ll_plus - ll_minus) / (2 * eps)
        return grad
    
    def gradient_prior(self, params: np.ndarray) -> np.ndarray:
        """
        Gradient of log-prior w.r.t. params.
        
        Returns:
            Gradient array
        """
        params = np.asarray(params, dtype=float)
        if self.prior_mean is None or self.prior_covariance is None:
            return np.zeros_like(params)
        if self._prior_precision is not None:
            # ∇_θ log p(θ) = Σ₀⁻¹(μ₀ − θ)
            return self._prior_precision @ (self.prior_mean - params)
        
        grad = np.array([self.gradient_prior_scalar(params, i) 
                         for i in range(len(params))])
        return grad
    
    def gradient_prior_scalar(self, params: np.ndarray, i: int) -> float:
        """
        Gradient of log-prior component i.
        
        For multivariate Gaussian: ∇_θ log p(θ) = Σ₀⁻¹(μ₀ - θ)
        """
        eps = 1e-6
        params_plus = params.copy()
        params_plus[i] += eps
        params_minus = params.copy()
        params_minus[i] -= eps
        
        lp_plus = self.prior(params_plus)
        lp_minus = self.prior(params_minus)
        grad = (lp_plus - lp_minus) / (2 * eps)
        return grad


class GenericAdjointSolver:
    """
    Generic adjoint solver interface.
    
    Solves primal equation: L[u] = f
    Solves adjoint equation: L*[λ] = residual
    
    Can use analytical adjoint operator or numerical differentiation.
    """
    
    def __init__(self, primal_equation: str = None, 
                 adjoint_equation: str = None,
                 analytical_adjoint_operator: Callable = None):
        """
        Args:
            primal_equation: String representation of primal PDE
            adjoint_equation: String representation of adjoint PDE
            analytical_adjoint_operator: Optional function L*(λ) for analytical adjoint
        """
        self.primal_equation = primal_equation
        self.adjoint_equation = adjoint_equation
        self.analytical_adjoint_operator = analytical_adjoint_operator
    
    def solve_primal(self, params: np.ndarray, 
                     space: np.ndarray = None,
                     **kwargs) -> np.ndarray:
        """
        Solve primal equation.
        
        Args:
            params: Model parameters
            space: Spatial/temporal grid
            **kwargs: Additional arguments
            
        Returns:
            Solution field
        """
        # Base implementation - must be overridden by subclasses
        raise NotImplementedError("Subclasses must implement solve_primal")
    
    def solve_adjoint(self, residual: np.ndarray, 
                      space: np.ndarray = None,
                      **kwargs) -> np.ndarray:
        """
        Solve adjoint equation.
        
        Args:
            residual: Forward residual (data - model)
            space: Spatial/temporal grid
            **kwargs: Additional arguments
            
        Returns:
            Adjoint solution
        """
        # Base implementation - must be overridden by subclasses
        raise NotImplementedError("Subclasses must implement solve_adjoint")
    
    def extract_model_prediction(self, solution: np.ndarray, 
                                  space: np.ndarray = None) -> np.ndarray:
        """
        Extract model prediction from adjoint solution.
        
        Args:
            solution: Adjoint solution
            space: Spatial/temporal grid
            
        Returns:
            Model prediction array
        """
        # Base implementation - must be overridden by subclasses
        raise NotImplementedError("Subclasses must implement extract_model_prediction")


class PCASampler:
    """
    PCA-based posterior sampling.
    
    Estimates local covariance from Hessian (quadratic approximation),
    performs PCA, and samples from principal components.
    """
    
    def __init__(self, n_components: int = 10,
                 n_samples: int = 100,
                 covariance_threshold: float = 1e-10):
        """
        Args:
            n_components: Number of principal components to retain
            n_samples: Number of samples to draw
            covariance_threshold: Threshold for zeroing small eigenvalues
        """
        self.n_components = n_components
        self.n_samples = n_samples
        self.covariance_threshold = covariance_threshold
    
    def estimate_covariance(self, hessian: np.ndarray) -> np.ndarray:
        """
        Estimate posterior covariance from Hessian.
        
        For quadratic approximation: Σ ≈ -H⁻¹
        """
        # Zero out small eigenvalues for numerical stability
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        eigenvalues = np.maximum(eigenvalues, self.covariance_threshold)
        
        # Covariance = H⁻¹ = V @ Λ⁻¹ @ Vᵀ (H is Hessian of negative log-posterior, so positive)
        eigenvalues_inv = 1.0 / eigenvalues
        covariance = eigenvectors @ np.diag(eigenvalues_inv) @ eigenvectors.T
        
        # Ensure positive semi-definite
        covariance = (covariance + covariance.T) / 2
        return covariance
    
    def pca(self, covariance: np.ndarray, n_components: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform PCA on covariance matrix.
        
        Returns:
            Tuple of (eigenvectors, eigenvalues)
        """
        if n_components is None:
            n_components = min(self.n_components, covariance.shape[0])
        
        # Eigendecomposition for symmetric positive semi-definite matrices
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        
        # Sort by descending eigenvalue
        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]
        
        # Truncate to n_components
        if n_components < eigenvalues.shape[0]:
            eigenvectors = eigenvectors[:, :n_components]
            eigenvalues = eigenvalues[:n_components]
        
        return eigenvectors, eigenvalues
    
    def sample(self, params: np.ndarray, 
               hessian: np.ndarray,
               n_components: int = None,
               mean: np.ndarray = None) -> np.ndarray:
        """
        Draw samples from posterior using PCA.
        
        Args:
            params: Current parameter point
            hessian: Hessian of log-posterior
            n_components: Number of components to use (default from __init__)
            mean: Mean of samples (default: params)
            
        Returns:
            Array of shape (n_samples, n_components)
        """
        if n_components is None:
            n_components = self.n_components
        
        # Estimate covariance
        covariance = self.estimate_covariance(hessian)
        
        # Perform PCA
        eigenvectors, eigenvalues = self.pca(covariance, n_components)
        
        # Set of samples
        mean = params if mean is None else mean
        
        # Generate random samples from standard normal
        rng = np.random.default_rng(42)
        z = rng.standard_normal((n_components, self.n_samples))
        
        # Transform to principal component space
        samples = mean.reshape(-1, 1) + eigenvectors @ (np.diag(np.sqrt(eigenvalues)) @ z)
        samples = samples.T
        
        return samples


class BFGSOptimizer:
    """BFGS quasi-Newton optimizer with adjoint acceleration."""
    
    def __init__(self, 
                 max_iterations: int = 100,
                 tolerance: float = 1e-6,
                 line_search_method: str = 'wolfe',
                 regularization_strength: float = 1.0):
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.line_search_method = line_search_method
        self.regularization_strength = regularization_strength
    
    def optimize(self, 
                 objective: Callable,
                 gradient: Callable,
                 initial_params: np.ndarray,
                 prior_mean: np.ndarray = None,
                 prior_covariance: np.ndarray = None) -> Dict:
        """
        BFGS optimization with analytical gradient.
        
        Args:
            objective: Objective function (data misfit + regularization)
            gradient: Gradient function (returns gradient + components)
            initial_params: Starting parameters
            prior_mean: Prior mean for regularization
            prior_covariance: Prior covariance for regularization
            
        Returns:
            Dictionary with optimization history and final parameters
        """
        p = initial_params.copy()
        d = len(p)
        
        # Initialize history
        p_history = [p.copy()]
        grad_history = []
        obj_history = []
        H_history = [np.eye(d)]
        
        # Prior regularization
        if prior_mean is not None and prior_covariance is not None:
            p_bar = prior_mean
            C_p = prior_covariance
        else:
            p_bar = np.zeros(d)
            C_p = np.eye(d)
        
        k = 0
        converged = False
        
        while k < self.max_iterations:
            # Compute objective and gradient
            obj_val = objective(p)
            grad_val = gradient(p)
            
            obj_history.append(obj_val)
            grad_history.append(grad_val)
            
            # Check convergence
            if np.linalg.norm(grad_val) < self.tolerance:
                converged = True
                break
            
            # Search direction: s = -H @ grad
            s = -H_history[-1] @ grad_val
            
            # Line search
            tau = self._line_search(objective, gradient, p, s)
            if tau <= 0:
                break
            
            # Update parameters
            s = tau * s
            p_new = p + s
            p = p_new.copy()
            p_history.append(p.copy())
            
            # Update Hessian approximation (BFGS)
            # Need gradient at new point
            grad_new = gradient(p)
            
            # BFGS update
            y = grad_new - grad_val
            s_arr = s.reshape(-1, 1)
            y_arr = y.reshape(-1, 1)
            ys = float((y_arr.T @ s_arr)[0, 0])
            
            if ys > 1e-16:
                rho = 1.0 / ys
                A = np.eye(d) - rho * (s_arr @ y_arr.T)
                B = np.eye(d) - rho * (y_arr @ s_arr.T)
                H_new = A @ H_history[-1] @ B + rho * (s_arr @ s_arr.T)
                H_history.append(H_new)
            else:
                # Curvature condition not satisfied - keep previous Hessian
                H_history.append(H_history[-1])
            
            k += 1
            
            if k % 10 == 0:
                print(f"Iteration {k}: obj={obj_val:.6e}, grad={np.linalg.norm(grad_val):.6e}")
        
        return {
            'params': p,
            'history': {
                'parameters': p_history,
                'objectives': obj_history,
                'gradients': grad_history,
                'hessian': H_history
            },
            'converged': converged,
            'iterations': k
        }
    
    def _line_search(self, objective: Callable, gradient: Callable,
                      p: np.ndarray, s: np.ndarray) -> float:
        """Backtracking line search with Wolfe conditions."""
        alpha = 1.0
        c1 = 1e-4
        c2 = 0.9
        
        grad_val = gradient(p)
        f_val = objective(p)
        
        while True:
            p_new = p + alpha * s
            grad_new = gradient(p_new)
            f_new = objective(p_new)
            
            # Sufficient decrease (Armijo)
            armijo = f_new <= f_val + c1 * alpha * grad_val @ s
            
            # Curvature condition (Wolfe)
            curvature = grad_new @ s >= c2 * grad_val @ s
            
            if armijo and curvature:
                return alpha
            
            alpha *= 0.5
            if alpha < 1e-10:
                return 0.0


def numerical_hessian_vector_product(f: Callable, 
                                     params: np.ndarray,
                                     vector: np.ndarray,
                                     eps: float = 1e-5) -> float:
    """
    Compute Hessian-vector product using finite differences.
    
    (H @ v)_i = ∂²f/∂θ_i∂θ_j * v_j
    
    Args:
        f: Function to differentiate
        params: Current parameters
        vector: Direction vector
        eps: Step size for finite differences
        
    Returns:
        Hessian-vector product as scalar
    """
    d = len(params)
    hvp = np.zeros(d)
    
    for i in range(d):
        params_plus = params.copy()
        params_plus[i] += eps * vector[i]
        params_minus = params.copy()
        params_minus[i] -= eps * vector[i]
        
        f_plus = f(params_plus)
        f_minus = f(params_minus)
        
        hvp[i] = (f_plus - f_minus) / (2 * eps)
    
    return hvp


class MCMCSampler:
    """
    Metropolis-Hastings MCMC sampler.
    
    Samples from posterior using random walk proposal. Can use either an
    isotropic Gaussian proposal (``proposal_std``) or a full multivariate
    Gaussian proposal covariance (``proposal_cov``).
    """
    
    def __init__(self, 
                 n_samples: int = 1000,
                 burn_in: int = 200,
                 proposal_std: float = 0.1,
                 proposal_cov: np.ndarray = None,
                 seed: int = 42):
        self.n_samples = n_samples
        self.burn_in = burn_in
        self.proposal_std = proposal_std
        self.proposal_cov = proposal_cov
        self.seed = seed
        self.acceptance_rate = 0.0
    
    def sample(self, log_posterior: callable, 
               initial_params: np.ndarray) -> np.ndarray:
        n_params = len(initial_params)
        n_total = self.n_samples + self.burn_in
        samples = np.zeros((n_total, n_params))
        samples[0] = initial_params.copy()
        
        current_log_post = log_posterior(initial_params)
        
        rng = np.random.default_rng(self.seed)
        
        if self.proposal_cov is not None:
            L = np.linalg.cholesky(np.asarray(self.proposal_cov, dtype=float))
        else:
            L = None
        
        accepted = 0
        
        for i in range(1, n_total):
            if L is not None:
                step = L @ rng.standard_normal(n_params)
            else:
                step = rng.normal(0, self.proposal_std, n_params)
            
            proposal = samples[i-1] + step
            proposal_log_post = log_posterior(proposal)
            
            log_alpha = proposal_log_post - current_log_post
            if np.log(rng.random()) < log_alpha:
                samples[i] = proposal
                current_log_post = proposal_log_post
                if i >= self.burn_in:
                    accepted += 1
            else:
                samples[i] = samples[i-1]
        
        # Acceptance rate over post-burn-in iterations
        denom = max(1, n_total - self.burn_in - 1)
        self.acceptance_rate = accepted / denom
        
        return samples[self.burn_in:]


def numerical_hessian(f: Callable, 
                      params: np.ndarray,
                      eps: float = 1e-5) -> np.ndarray:
    """
    Compute Hessian using finite differences.
    
    Args:
        f: Function to differentiate
        params: Current parameters
        eps: Step size for finite differences
        
    Returns:
        Hessian matrix
    """
    d = len(params)
    H = np.zeros((d, d))
    
    for i in range(d):
        for j in range(i, d):
            params_pp = params.copy()
            params_pp[i] += eps
            params_pp[j] += eps
            
            params_pm = params.copy()
            params_pm[i] += eps
            params_pm[j] -= eps
            
            params_mp = params.copy()
            params_mp[i] -= eps
            params_mp[j] += eps
            
            params_mm = params.copy()
            params_mm[i] -= eps
            params_mm[j] -= eps
            
            f_pp = f(params_pp)
            f_pm = f(params_pm)
            f_mp = f(params_mp)
            f_mm = f(params_mm)
            
            H[i, j] = (f_pp - f_pm - f_mp + f_mm) / (4 * eps**2)
            H[j, i] = H[i, j]
    
    return H