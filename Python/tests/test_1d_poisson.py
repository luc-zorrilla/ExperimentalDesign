"""
1D Poisson Test Case

Simple 1D Poisson equation with unknown source term amplitude.

Primal: -u''(x) = f(x), u(0) = u(1) = 0
Data: Observations at specific x points with Gaussian noise

Model prediction: u(x)
"""

import numpy as np
from framework_core import (
    ModelInterface, GaussianNoiseModel, BayesianInference,
    GenericAdjointSolver, PCASampler, numerical_hessian,
    tridiagonal_solve, invert_tridiagonal
)


class Poisson1D(ModelInterface):
    """
    1D Poisson equation with unknown source term amplitude.
    
    Parameters:
        alpha: Source term amplitude (unknown, to infer)
        u0: Boundary condition value (known)
    """
    
    def __init__(self, 
                 alpha: float = 1.0,
                 u0: float = 0.0,
                 n_space: int = 50):
        """
        Args:
            alpha: Source term amplitude
            u0: Boundary condition value
            n_space: Number of spatial grid points
        """
        self.alpha = alpha
        self.u0 = u0
        self.n_space = n_space
        
        # Create spatial grid
        self.x = np.linspace(0, 1, n_space)
        self.dx = 1.0 / (n_space - 1)
        
        # Pre-allocate solution array
        self.primal_solution = np.zeros(n_space)
        # The spatial operator is constant; cache its inverse and the linear
        # basis solutions once so every primal solve is a cheap vector op.
        self._operator_cache = None
        self._basis_cache = None
    
    def _prepare_operator(self):
        if self._operator_cache is None:
            n = self.n_space
            a = np.ones(n - 2)
            b = -2.0 * np.ones(n - 2)
            c = np.ones(n - 2)
            inv = invert_tridiagonal(a, b, c)
            sin_inner = np.sin(np.pi * self.x[1:-1])
            self._operator_cache = (a, b, c, inv, sin_inner)
        return self._operator_cache
    
    def solve_primal(self, params: np.ndarray, **kwargs) -> np.ndarray:
        """
        Solve 1D Poisson equation: -u''(x) = alpha * sin(pi*x)
        
        Using finite differences: (u_{i-1} - 2u_i + u_{i+1})/dx^2 = -alpha * sin(pi*x_i)
        """
        self.alpha = float(params[0])
        alpha = self.alpha
        
        n = self.n_space
        dx = self.dx
        _, _, _, inv, sin_inner = self._prepare_operator()
        
        if self._basis_cache is None or self._basis_cache[0] != self.u0:
            # RHS = -dx² α sin(πx) with Dirichlet boundary contributions.
            basis_sin = inv @ (-dx**2 * sin_inner)
            bc_rhs = np.zeros(n - 2)
            bc_rhs[0] -= 1.0
            bc_rhs[-1] -= 1.0
            basis_bc = inv @ bc_rhs
            self._basis_cache = (self.u0, basis_sin, basis_bc)
        _, basis_sin, basis_bc = self._basis_cache
        
        u = np.zeros(n)
        u[0] = self.u0
        u[-1] = self.u0
        u[1:-1] = alpha * basis_sin + self.u0 * basis_bc
        self.primal_solution = u
        return u
    
    def _solve_tridiagonal(self, a, b, c, rhs) -> np.ndarray:
        """Thomas algorithm for tridiagonal systems."""
        return tridiagonal_solve(a, b, c, rhs)
    
    def adjoint_equation(self, residual: np.ndarray, **kwargs) -> tuple:
        """
        Define adjoint equation.
        
        Adjoint: -λ'' = residual, λ(0) = λ(1) = 0
        """
        adjoint_pde = "-λ'' = residual, λ(0) = λ(1) = 0"
        adjoint_bc = "λ(0) = λ(1) = 0"
        return adjoint_pde, adjoint_bc
    
    def compute_data_residual(self, data: np.ndarray, 
                              model_solution: np.ndarray) -> np.ndarray:
        """
        Compute residual between data and model.
        
        Args:
            data: Observed data values
            model_solution: Model prediction array
        
        Returns:
            Residual array
        """
        # data is the observed values at specific x points
        # model_solution is the full solution
        # We need to extract the model values at the observation points
        # For simplicity, assume data corresponds to the first n_obs points
        n_obs = len(data)
        x_obs = np.linspace(0.1, 0.9, n_obs)
        model_obs = np.interp(x_obs, self.x, model_solution)
        return data - model_obs
    
    def extract_model_prediction(self, solution: np.ndarray, 
                                  space: np.ndarray = None) -> np.ndarray:
        """
        Extract model prediction from solution.
        
        Returns model solution at observation points
        """
        return solution


def create_test_data(alpha_true: float, 
                     n_obs: int = 20,
                     noise_sigma: float = 0.1) -> tuple:
    """
    Generate synthetic data with known ground truth.
    
    Returns:
        noisy_data: Observation values
        noise_sigma: Noise standard deviation
        x_obs: Observation points
    """
    np.random.seed(42)
    
    # Create observation points
    x_obs = np.linspace(0.1, 0.9, n_obs)
    
    # Compute true model solution
    model = Poisson1D(alpha=alpha_true, u0=0.0, n_space=100)
    true_solution = model.solve_primal([alpha_true])
    
    # Extract observations with noise
    noise = np.random.normal(0, noise_sigma, n_obs)
    true_obs = np.interp(x_obs, model.x, true_solution)
    noisy_data = true_obs + noise
    
    return noisy_data, noise_sigma, x_obs


def run_test():
    """Run complete test: inference + posterior sampling."""
    print("="*60)
    print("1D Poisson Test: Bayesian Inference + Posterior Sampling")
    print("="*60)
    
    # Ground truth parameters
    alpha_true = 2.0
    print(f"\nGround truth: α = {alpha_true}")
    
    # Generate synthetic data
    noisy_data, noise_sigma, x_obs = create_test_data(alpha_true, n_obs=20)
    print(f"Noise level: σ = {noise_sigma}")
    
    # 1. Bayesian Inference
    print("\n" + "-"*40)
    print("STEP 1: Bayesian Inference")
    print("-"*40)
    
    # Likelihood: Gaussian noise
    noise_model = GaussianNoiseModel(sigma=noise_sigma)
    
    # Model solution function
    def model_solution(params):
        model = Poisson1D(alpha=params[0], u0=0.0, n_space=50)
        return model.solve_primal(params)
    
    # Extract observations from model solution
    def extract_obs(sol):
        return np.interp(x_obs, np.linspace(0, 1, 50), sol)
    
    # Likelihood wrapper: takes params and returns log-likelihood
    def likelihood(params):
        sol = model_solution(params)
        obs = extract_obs(sol)
        return noise_model.log_likelihood(noisy_data, obs)
    
    # Prior: Gaussian on α with mean 1.0 and variance 1.0
    prior_mean = np.array([1.0])
    prior_covariance = np.array([[1.0]])
    prior = lambda params: -0.5 * np.sum(
        np.linalg.solve(prior_covariance, params - prior_mean)**2
    )
    
    # Build Bayesian inference object
    bayes = BayesianInference(
        likelihood=likelihood,
        prior=prior,
        prior_mean=prior_mean,
        prior_covariance=prior_covariance
    )
    
    # Initial guess
    alpha_init = 1.0
    
    # 2. BFGS Optimization
    print("\nBFGS Optimization:")
    from framework_core import BFGSOptimizer
    
    optimizer = BFGSOptimizer(
        max_iterations=100,
        tolerance=1e-6,
        line_search_method='wolfe'
    )
    
    # Objective: -log_posterior (negative log-posterior)
    objective = lambda params: -bayes.log_posterior(params)
    
    # Gradient: -gradient_log_posterior
    gradient = lambda params: -bayes.gradient_log_posterior(params)
    
    result = optimizer.optimize(
        objective=objective,
        gradient=gradient,
        initial_params=np.array([alpha_init])
    )
    
    alpha_map = result['params'][0]
    print(f"MAP estimate: α = {alpha_map:.6f}")
    print(f"Converged: {result['converged']}")
    print(f"Iterations: {result['iterations']}")
    
    # 3. Posterior Sampling
    print("\n" + "-"*40)
    print("STEP 2: Posterior Sampling (PCA)")
    print("-"*40)
    
    # Compute Hessian at MAP using finite differences
    eps = 1e-5
    alpha_map_arr = np.array([alpha_map])
    H = numerical_hessian(objective, alpha_map_arr, eps)
    print(f"Hessian at MAP: [{H[0,0]:.6f}]")
    
    # PCA sampling
    sampler = PCASampler(n_components=1, n_samples=50)
    samples = sampler.sample(
        params=alpha_map_arr,
        hessian=H,
        n_components=1
    )
    
    print(f"\nSample statistics (n={len(samples)}):")
    print(f"  Mean:  α = {np.mean(samples):.6f}")
    print(f"  Std:   α = {np.std(samples):.6f}")
    print(f"  Min:   α = {np.min(samples):.6f}")
    print(f"  Max:   α = {np.max(samples):.6f}")
    
    # 4. Model Evaluation
    print("\n" + "-"*40)
    print("STEP 3: Model Evaluation")
    print("-"*40)
    
    # True model
    true_model = Poisson1D(alpha=alpha_true, u0=0.0, n_space=100)
    true_solution = true_model.solve_primal([alpha_true])
    true_obs = np.interp(x_obs, true_model.x, true_solution)
    
    # MAP model
    map_model = Poisson1D(alpha=alpha_map, u0=0.0, n_space=100)
    map_solution = map_model.solve_primal([alpha_map])
    map_obs = np.interp(x_obs, map_model.x, map_solution)
    
    # Compute errors
    mse_true = np.mean((true_obs - noisy_data)**2)
    mse_map = np.mean((map_obs - noisy_data)**2)
    
    print(f"\nMSE at observation points:")
    print(f"  True model:  {mse_true:.6f}")
    print(f"  MAP model:   {mse_map:.6f}")
    
    # 5. Visualization
    print("\n" + "-"*40)
    print("STEP 4: Visualization")
    print("-"*40)
    
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Plot 1: Solutions
        x = np.linspace(0, 1, 100)
        ax1.plot(x, true_solution, 'k-', linewidth=2, label=f'True (α={alpha_true})')
        ax1.plot(x, map_solution, 'b--', linewidth=2, label=f'MAP (α={alpha_map:.3f})')
        ax1.scatter(x_obs, noisy_data, c='r', s=20, label='Data')
        ax1.set_xlabel('x')
        ax1.set_ylabel('u(x)')
        ax1.set_title('Poisson Solution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Posterior samples
        ax2.hist(samples.flatten(), bins=20, alpha=0.7, edgecolor='black')
        ax2.axvline(alpha_true, color='k', linestyle='--', linewidth=2, label=f'True α={alpha_true}')
        ax2.axvline(alpha_map, color='b', linestyle='--', linewidth=2, label=f'MAP α={alpha_map:.3f}')
        ax2.set_xlabel('α')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Posterior Samples (PCA)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('1d_poisson_posterior.png', dpi=150)
        print("Saved plot to: 1d_poisson_posterior.png")
        
    except ImportError:
        print("matplotlib not available - skipping visualization")
    
    print("\n" + "="*60)
    print("Test completed successfully!")
    print("="*60)
    
    return {
        'alpha_true': alpha_true,
        'alpha_map': alpha_map,
        'samples': samples,
        'noise_sigma': noise_sigma
    }


if __name__ == "__main__":
    run_test()
