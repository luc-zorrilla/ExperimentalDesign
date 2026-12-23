"""
Density Model Test Case

Spherical Poisson equation with unknown density parameters.

Primal: (1/r²) d/dr (r² dφ/dr) = -ρ(r), φ(A) = 0, dφ/dr(a) = 0
Data: Observations at specific r points with Gaussian noise

Model prediction: φ(r)
Density: ρ(r) = A * exp(-(r-r0)²/(2σ²))
"""

import numpy as np
from framework_core import (
    ModelInterface, GaussianNoiseModel, BayesianInference,
    GenericAdjointSolver, PCASampler, numerical_hessian,
    tridiagonal_solve, invert_tridiagonal, spherical_radial_operator
)


class DensityModel(ModelInterface):
    """
    Spherical Poisson equation with parametric density.
    
    Parameters:
        A: Density amplitude (unknown)
        r0: Density center (unknown)
        sigma: Density width (unknown)
    """
    
    def __init__(self, 
                 A: float = 1.0,
                 r0: float = 0.05,
                 sigma: float = 0.02,
                 a: float = 0.01,
                 A_outer: float = 0.1,
                 n_space: int = 100):
        """
        Args:
            A: Density amplitude
            r0: Density center
            sigma: Density width
            a: Inner radius
            A_outer: Outer radius
            n_space: Number of spatial grid points
        """
        self.A = A
        self.r0 = r0
        self.sigma = sigma
        self.a = a
        self.A_outer = A_outer
        self.n_space = n_space
        
        # Create spatial grid
        self.r = np.linspace(a, A_outer, n_space)
        self.dr = (A_outer - a) / (n_space - 1)
        
        # Pre-allocate solution array
        self.primal_solution = np.zeros(n_space)
        self._operator_cache = None
        self._operator_key = None

    def _prepare_operator(self):
        key = (self.a, self.A_outer, self.n_space)
        if self._operator_cache is None or self._operator_key != key:
            alpha, beta, gamma = spherical_radial_operator(self.r)
            inv = invert_tridiagonal(alpha, beta, gamma)
            self._operator_cache = (alpha, beta, gamma, inv)
            self._operator_key = key
        return self._operator_cache

    def density(self, r, params):
        """Parametric Gaussian density."""
        A, r0, sigma = params
        sig_sq = max(float(sigma) ** 2, 1e-24)
        return A * np.exp(-(r - r0)**2 / (2 * sig_sq))

    def solve_primal(self, params: np.ndarray, **kwargs) -> np.ndarray:
        """
        Solve spherical Poisson equation with parametric density.
        """
        A, r0, sigma = (float(params[0]), float(params[1]), float(params[2]))
        self.A = A
        self.r0 = r0
        self.sigma = sigma
        n = self.n_space
        _, _, _, inv = self._prepare_operator()
        
        # The spherical operator is fixed; only the density RHS depends on
        # the inferred parameters.  Unknowns are the inner boundary node and
        # all interior nodes; the outer Dirichlet node is exactly zero.
        r_nodes = self.r[:-1]
        sig_sq = max(sigma ** 2, 1e-24)
        rho_nodes = A * np.exp(-(r_nodes - r0)**2 / (2 * sig_sq))
        u = np.zeros(n)
        u[:-1] = inv @ (-rho_nodes)
        self.primal_solution = u
        return u

    def _solve_tridiagonal(self, a, b, c, rhs) -> np.ndarray:
        """Thomas algorithm for tridiagonal systems."""
        return tridiagonal_solve(a, b, c, rhs)
    
    def adjoint_equation(self, residual: np.ndarray, **kwargs) -> tuple:
        adjoint_pde = "(1/r²) d/dr (r² dλ/dr) = residual, λ(A) = 0, dλ/dr(a) = 0"
        adjoint_bc = "λ(A) = 0, dλ/dr(a) = 0"
        return adjoint_pde, adjoint_bc
    
    def compute_data_residual(self, data: np.ndarray, 
                              model_solution: np.ndarray) -> np.ndarray:
        n_obs = len(data)
        r_obs = np.linspace(self.a, self.A_outer, n_obs)
        model_obs = np.interp(r_obs, self.r, model_solution)
        return data - model_obs
    
    def extract_model_prediction(self, solution: np.ndarray, 
                                  space: np.ndarray = None) -> np.ndarray:
        return solution


class MCMCSampler:
    """
    Metropolis-Hastings MCMC sampler.
    
    Samples from posterior using random walk proposal.
    """
    
    def __init__(self, 
                 n_samples: int = 1000,
                 burn_in: int = 200,
                 proposal_std: float = 0.1):
        """
        Args:
            n_samples: Number of samples to draw
            burn_in: Number of burn-in samples to discard
            proposal_std: Standard deviation of proposal distribution
        """
        self.n_samples = n_samples
        self.burn_in = burn_in
        self.proposal_std = proposal_std
    
    def sample(self, log_posterior: callable, 
               initial_params: np.ndarray) -> np.ndarray:
        """
        Run Metropolis-Hastings MCMC.
        
        Args:
            log_posterior: Log-posterior function
            initial_params: Starting parameters
        
        Returns:
            Array of samples (n_samples, n_params)
        """
        n_params = len(initial_params)
        samples = np.zeros((self.n_samples + self.burn_in, n_params))
        samples[0] = initial_params.copy()
        
        current_log_post = log_posterior(initial_params)
        
        rng = np.random.default_rng(42)
        
        for i in range(1, self.n_samples + self.burn_in):
            # Proposal
            proposal = samples[i-1] + rng.normal(0, self.proposal_std, n_params)
            proposal_log_post = log_posterior(proposal)
            
            # Acceptance probability
            log_alpha = proposal_log_post - current_log_post
            alpha = min(1.0, np.exp(log_alpha))
            
            # Accept or reject
            if rng.random() < alpha:
                samples[i] = proposal
                current_log_post = proposal_log_post
            else:
                samples[i] = samples[i-1]
        
        # Discard burn-in
        return samples[self.burn_in:]


def create_test_data(params_true: np.ndarray, 
                     n_obs: int = 20,
                     noise_sigma: float = 0.01) -> tuple:
    """
    Generate synthetic data with known ground truth.
    """
    np.random.seed(42)
    
    # Create observation points
    r_obs = np.linspace(0.02, 0.09, n_obs)
    
    # Compute true model solution
    model = DensityModel(A=params_true[0], r0=params_true[1], 
                        sigma=params_true[2], a=0.01, A_outer=0.1, n_space=100)
    true_solution = model.solve_primal(params_true)
    
    # Extract observations with noise
    noise = np.random.normal(0, noise_sigma, n_obs)
    true_obs = np.interp(r_obs, model.r, true_solution)
    noisy_data = true_obs + noise
    
    return noisy_data, noise_sigma, r_obs


def run_test():
    """Run complete test: inference + posterior sampling."""
    print("="*60)
    print("Density Model Test: Bayesian Inference + MCMC Sampling")
    print("="*60)
    
    # Ground truth parameters
    params_true = np.array([2.0, 0.05, 0.02])
    print(f"\nGround truth: A={params_true[0]}, r0={params_true[1]}, sigma={params_true[2]}")
    
    # Generate synthetic data
    noisy_data, noise_sigma, r_obs = create_test_data(params_true, n_obs=20)
    print(f"Noise level: σ = {noise_sigma}")
    
    # 1. Bayesian Inference
    print("\n" + "-"*40)
    print("STEP 1: Bayesian Inference")
    print("-"*40)
    
    # Likelihood: Gaussian noise
    noise_model = GaussianNoiseModel(sigma=noise_sigma)
    
    # Model solution function
    def model_solution(params):
        model = DensityModel(A=params[0], r0=params[1], sigma=params[2],
                            a=0.01, A_outer=0.1, n_space=50)
        return model.solve_primal(params)
    
    # Extract observations from model solution
    def extract_obs(sol):
        return np.interp(r_obs, np.linspace(0.01, 0.1, 50), sol)
    
    # Likelihood wrapper
    def likelihood(params):
        sol = model_solution(params)
        obs = extract_obs(sol)
        return noise_model.log_likelihood(noisy_data, obs)
    
    # Prior: Gaussian on params
    prior_mean = np.array([1.0, 0.05, 0.02])
    prior_covariance = np.diag([1.0, 0.01, 0.001])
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
    params_init = np.array([1.0, 0.05, 0.02])
    
    # 2. BFGS Optimization
    print("\nBFGS Optimization:")
    from framework_core import BFGSOptimizer
    
    optimizer = BFGSOptimizer(
        max_iterations=100,
        tolerance=1e-6,
        line_search_method='wolfe'
    )
    
    objective = lambda params: -bayes.log_posterior(params)
    gradient = lambda params: -bayes.gradient_log_posterior(params)
    
    result = optimizer.optimize(
        objective=objective,
        gradient=gradient,
        initial_params=params_init
    )
    
    params_map = result['params']
    print(f"MAP estimate: A={params_map[0]:.4f}, r0={params_map[1]:.4f}, sigma={params_map[2]:.4f}")
    print(f"Converged: {result['converged']}")
    print(f"Iterations: {result['iterations']}")
    
    # 3. PCA Sampling
    print("\n" + "-"*40)
    print("STEP 2: Posterior Sampling (PCA)")
    print("-"*40)
    
    eps = 1e-5
    H = numerical_hessian(objective, params_map, eps)
    print(f"Hessian eigenvalues: {np.linalg.eigvalsh(H)}")
    
    sampler = PCASampler(n_components=3, n_samples=50)
    samples_pca = sampler.sample(
        params=params_map,
        hessian=H,
        n_components=3
    )
    
    print(f"\nPCA Sample statistics:")
    print(f"  Mean: A={np.mean(samples_pca[:,0]):.4f}, r0={np.mean(samples_pca[:,1]):.4f}, sigma={np.mean(samples_pca[:,2]):.4f}")
    print(f"  Std:  A={np.std(samples_pca[:,0]):.4f}, r0={np.std(samples_pca[:,1]):.4f}, sigma={np.std(samples_pca[:,2]):.4f}")
    
    # 4. MCMC Sampling
    print("\n" + "-"*40)
    print("STEP 3: MCMC Sampling (Metropolis-Hastings)")
    print("-"*40)
    
    mcmc = MCMCSampler(n_samples=500, burn_in=100, proposal_std=0.05)
    samples_mcmc = mcmc.sample(
        log_posterior=bayes.log_posterior,
        initial_params=params_map
    )
    
    print(f"\nMCMC Sample statistics (n={len(samples_mcmc)}):")
    print(f"  Mean: A={np.mean(samples_mcmc[:,0]):.4f}, r0={np.mean(samples_mcmc[:,1]):.4f}, sigma={np.mean(samples_mcmc[:,2]):.4f}")
    print(f"  Std:  A={np.std(samples_mcmc[:,0]):.4f}, r0={np.std(samples_mcmc[:,1]):.4f}, sigma={np.std(samples_mcmc[:,2]):.4f}")
    
    # 5. Model Evaluation
    print("\n" + "-"*40)
    print("STEP 4: Model Evaluation")
    print("-"*40)
    
    true_model = DensityModel(A=params_true[0], r0=params_true[1], sigma=params_true[2],
                             a=0.01, A_outer=0.1, n_space=100)
    true_solution = true_model.solve_primal(params_true)
    true_obs = np.interp(r_obs, true_model.r, true_solution)
    
    map_model = DensityModel(A=params_map[0], r0=params_map[1], sigma=params_map[2],
                            a=0.01, A_outer=0.1, n_space=100)
    map_solution = map_model.solve_primal(params_map)
    map_obs = np.interp(r_obs, map_model.r, map_solution)
    
    mse_true = np.mean((true_obs - noisy_data)**2)
    mse_map = np.mean((map_obs - noisy_data)**2)
    
    print(f"\nMSE at observation points:")
    print(f"  True model:  {mse_true:.6f}")
    print(f"  MAP model:   {mse_map:.6f}")
    
    # 6. Visualization
    print("\n" + "-"*40)
    print("STEP 5: Visualization")
    print("-"*40)
    
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot 1: Solutions
        ax = axes[0, 0]
        ax.plot(true_model.r, true_solution, 'k-', linewidth=2, label='True')
        ax.plot(map_model.r, map_solution, 'b--', linewidth=2, label='MAP')
        ax.scatter(r_obs, noisy_data, c='r', s=20, label='Data')
        ax.set_xlabel('r')
        ax.set_ylabel('φ(r)')
        ax.set_title('Density Model Solution')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 2: PCA samples
        ax = axes[0, 1]
        ax.scatter(samples_pca[:, 0], samples_pca[:, 1], c=samples_pca[:, 2], cmap='viridis', s=50)
        ax.set_xlabel('A (PC1)')
        ax.set_ylabel('r0 (PC2)')
        ax.set_title('PCA Posterior Samples')
        ax.grid(True, alpha=0.3)
        
        # Plot 3: MCMC trace
        ax = axes[1, 0]
        ax.plot(samples_mcmc[:, 0], 'b-', alpha=0.5, label='A')
        ax.plot(samples_mcmc[:, 1], 'r-', alpha=0.5, label='r0')
        ax.plot(samples_mcmc[:, 2], 'g-', alpha=0.5, label='sigma')
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Parameter value')
        ax.set_title('MCMC Trace')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Plot 4: MCMC histograms
        ax = axes[1, 1]
        ax.hist(samples_mcmc[:, 0], bins=30, alpha=0.5, label='A', color='blue')
        ax.axvline(params_true[0], color='k', linestyle='--', linewidth=2)
        ax.axvline(params_map[0], color='b', linestyle='--', linewidth=2)
        ax.set_xlabel('A')
        ax.set_ylabel('Frequency')
        ax.set_title('MCMC Posterior (A)')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('density_model_posterior.png', dpi=150)
        print("Saved plot to: density_model_posterior.png")
        
    except ImportError:
        print("matplotlib not available - skipping visualization")
    
    print("\n" + "="*60)
    print("Test completed successfully!")
    print("="*60)
    
    return {
        'params_true': params_true,
        'params_map': params_map,
        'samples_pca': samples_pca,
        'samples_mcmc': samples_mcmc,
        'noise_sigma': noise_sigma
    }


if __name__ == "__main__":
    run_test()
