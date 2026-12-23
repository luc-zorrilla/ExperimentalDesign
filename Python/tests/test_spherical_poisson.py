"""
Spherical Poisson Test Case

Spherical Poisson equation with unknown charge.

Primal: (1/r²) d/dr (r² dφ/dr) = -ρ, φ(A) = 0, dφ/dr(a) = 0
Data: Observations at specific r points with Gaussian noise

Model prediction: φ(r)
"""

import numpy as np
from framework_core import (
    ModelInterface, GaussianNoiseModel, BayesianInference,
    GenericAdjointSolver, PCASampler, numerical_hessian,
    tridiagonal_solve, invert_tridiagonal, spherical_radial_operator
)


class SphericalPoisson(ModelInterface):
    """
    Spherical Poisson equation with unknown charge.
    
    Parameters:
        Q: Total charge (unknown, to infer)
        a: Inner radius of shell
        A: Outer radius of shell
    """
    
    def __init__(self, 
                 Q: float = 1.0,
                 a: float = 0.01,
                 A: float = 0.1,
                 n_space: int = 100):
        """
        Args:
            Q: Total charge
            a: Inner radius
            A: Outer radius
            n_space: Number of spatial grid points
        """
        self.Q = Q
        self.a = a
        self.A = A
        self.n_space = n_space
        
        # Create spatial grid
        self.r = np.linspace(a, A, n_space)
        self.dr = (A - a) / (n_space - 1)
        
        # Pre-allocate solution array
        self.primal_solution = np.zeros(n_space)
        self._operator_cache = None
        self._operator_key = None

    def _prepare_operator(self):
        key = (self.a, self.A, self.n_space)
        if self._operator_cache is None or self._operator_key != key:
            alpha, beta, gamma = spherical_radial_operator(self.r)
            inv = invert_tridiagonal(alpha, beta, gamma)
            volume = 4.0 / 3.0 * np.pi * (self.A**3 - self.a**3)
            m = self.n_space - 1
            basis_Q = inv @ (-np.ones(m) / volume)
            self._operator_cache = (alpha, beta, gamma, inv, basis_Q)
            self._operator_key = key
        return self._operator_cache

    def solve_primal(self, params: np.ndarray, **kwargs) -> np.ndarray:
        """
        Solve spherical Poisson equation.
        
        (1/r²) d/dr (r² dφ/dr) = -ρ
        
        where ρ = Q / (4/3 * π * (A³ - a³)) is uniform density
        
        Using finite differences with Neumann BC at r=a, Dirichlet at r=A.
        """
        self.Q = float(params[0])
        Q = self.Q
        n = self.n_space
        # The uniform-density RHS is linear in Q, so the unit-Q solution is
        # precomputed once and simply scaled at every call.
        _, _, _, _, basis_Q = self._prepare_operator()
        u = np.zeros(n)
        u[:-1] = Q * basis_Q
        self.primal_solution = u
        return u

    def _solve_tridiagonal(self, a, b, c, rhs) -> np.ndarray:
        """Thomas algorithm for tridiagonal systems."""
        return tridiagonal_solve(a, b, c, rhs)
    
    def adjoint_equation(self, residual: np.ndarray, **kwargs) -> tuple:
        """
        Define adjoint equation.
        
        Adjoint: (1/r²) d/dr (r² dλ/dr) = residual, λ(A) = 0, dλ/dr(a) = 0
        """
        adjoint_pde = "(1/r²) d/dr (r² dλ/dr) = residual, λ(A) = 0, dλ/dr(a) = 0"
        adjoint_bc = "λ(A) = 0, dλ/dr(a) = 0"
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
        n_obs = len(data)
        r_obs = np.linspace(self.a, self.A, n_obs)
        model_obs = np.interp(r_obs, self.r, model_solution)
        return data - model_obs
    
    def extract_model_prediction(self, solution: np.ndarray, 
                                  space: np.ndarray = None) -> np.ndarray:
        """
        Extract model prediction from solution.
        
        Returns model solution at observation points
        """
        return solution


def create_test_data(Q_true: float, 
                     n_obs: int = 20,
                     noise_sigma: float = 0.01) -> tuple:
    """
    Generate synthetic data with known ground truth.
    
    Returns:
        noisy_data: Observation values
        noise_sigma: Noise standard deviation
        r_obs: Observation points
    """
    np.random.seed(42)
    
    # Create observation points
    r_obs = np.linspace(0.02, 0.09, n_obs)
    
    # Compute true model solution
    model = SphericalPoisson(Q=Q_true, a=0.01, A=0.1, n_space=100)
    true_solution = model.solve_primal([Q_true])
    
    # Extract observations with noise
    noise = np.random.normal(0, noise_sigma, n_obs)
    true_obs = np.interp(r_obs, model.r, true_solution)
    noisy_data = true_obs + noise
    
    return noisy_data, noise_sigma, r_obs


def run_test():
    """Run complete test: inference + posterior sampling."""
    print("="*60)
    print("Spherical Poisson Test: Bayesian Inference + Posterior Sampling")
    print("="*60)
    
    # Ground truth parameters
    Q_true = 1.0
    print(f"\nGround truth: Q = {Q_true}")
    
    # Generate synthetic data
    noisy_data, noise_sigma, r_obs = create_test_data(Q_true, n_obs=20)
    print(f"Noise level: σ = {noise_sigma}")
    
    # 1. Bayesian Inference
    print("\n" + "-"*40)
    print("STEP 1: Bayesian Inference")
    print("-"*40)
    
    # Likelihood: Gaussian noise
    noise_model = GaussianNoiseModel(sigma=noise_sigma)
    
    # Model solution function
    def model_solution(params):
        model = SphericalPoisson(Q=params[0], a=0.01, A=0.1, n_space=50)
        return model.solve_primal(params)
    
    # Extract observations from model solution
    def extract_obs(sol):
        return np.interp(r_obs, np.linspace(0.01, 0.1, 50), sol)
    
    # Likelihood wrapper: takes params and returns log-likelihood
    def likelihood(params):
        sol = model_solution(params)
        obs = extract_obs(sol)
        return noise_model.log_likelihood(noisy_data, obs)
    
    # Prior: Gaussian on Q with mean 0.5 and variance 1.0
    prior_mean = np.array([0.5])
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
    Q_init = 0.5
    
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
        initial_params=np.array([Q_init])
    )
    
    Q_map = result['params'][0]
    print(f"MAP estimate: Q = {Q_map:.6f}")
    print(f"Converged: {result['converged']}")
    print(f"Iterations: {result['iterations']}")
    
    # 3. Posterior Sampling
    print("\n" + "-"*40)
    print("STEP 2: Posterior Sampling (PCA)")
    print("-"*40)
    
    # Compute Hessian at MAP using finite differences
    eps = 1e-5
    Q_map_arr = np.array([Q_map])
    H = numerical_hessian(objective, Q_map_arr, eps)
    print(f"Hessian at MAP: [{H[0,0]:.6f}]")
    
    # PCA sampling
    sampler = PCASampler(n_components=1, n_samples=50)
    samples = sampler.sample(
        params=Q_map_arr,
        hessian=H,
        n_components=1
    )
    
    print(f"\nSample statistics (n={len(samples)}):")
    print(f"  Mean:  Q = {np.mean(samples):.6f}")
    print(f"  Std:   Q = {np.std(samples):.6f}")
    print(f"  Min:   Q = {np.min(samples):.6f}")
    print(f"  Max:   Q = {np.max(samples):.6f}")
    
    # 4. Model Evaluation
    print("\n" + "-"*40)
    print("STEP 3: Model Evaluation")
    print("-"*40)
    
    # True model
    true_model = SphericalPoisson(Q=Q_true, a=0.01, A=0.1, n_space=100)
    true_solution = true_model.solve_primal([Q_true])
    true_obs = np.interp(r_obs, true_model.r, true_solution)
    
    # MAP model
    map_model = SphericalPoisson(Q=Q_map, a=0.01, A=0.1, n_space=100)
    map_solution = map_model.solve_primal([Q_map])
    map_obs = np.interp(r_obs, map_model.r, map_solution)
    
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
        ax1.plot(true_model.r, true_solution, 'k-', linewidth=2, label=f'True (Q={Q_true})')
        ax1.plot(map_model.r, map_solution, 'b--', linewidth=2, label=f'MAP (Q={Q_map:.3f})')
        ax1.scatter(r_obs, noisy_data, c='r', s=20, label='Data')
        ax1.set_xlabel('r')
        ax1.set_ylabel('φ(r)')
        ax1.set_title('Spherical Poisson Solution')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Plot 2: Posterior samples
        ax2.hist(samples.flatten(), bins=20, alpha=0.7, edgecolor='black')
        ax2.axvline(Q_true, color='k', linestyle='--', linewidth=2, label=f'True Q={Q_true}')
        ax2.axvline(Q_map, color='b', linestyle='--', linewidth=2, label=f'MAP Q={Q_map:.3f}')
        ax2.set_xlabel('Q')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Posterior Samples (PCA)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('spherical_poisson_posterior.png', dpi=150)
        print("Saved plot to: spherical_poisson_posterior.png")
        
    except ImportError:
        print("matplotlib not available - skipping visualization")
    
    print("\n" + "="*60)
    print("Test completed successfully!")
    print("="*60)
    
    return {
        'Q_true': Q_true,
        'Q_map': Q_map,
        'samples': samples,
        'noise_sigma': noise_sigma
    }


if __name__ == "__main__":
    run_test()
