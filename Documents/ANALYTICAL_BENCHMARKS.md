---
title: ANALYTICAL_BENCHMARKS
created_at: Wednesday, December 23rd 2026, 5:29:16 pm
last_modified_at: Wednesday, December 23rd 2026, 5:35:55 pm
---
# Analytical and Semi-Analytical Benchmarks

This document derives the reference solutions used by
`benchmark_analytical.py` and records the conventions of the finite-difference
operators.  The benchmarks validate:

1. **Forward primal solves** against exact or quadrature reference fields.
2. **Adjoint operators** against exact Green's-function solutions.
3. **Second-order convergence** under grid refinement (`n = 25 ... 400`).
4. **Exact-posterior MCMC** for the linear-Gaussian 1D and spherical models
   against the analytical posterior mean and standard deviation.
5. **Marginal likelihoods** for model comparison, including exact linear-
   Gaussian values, Laplace approximations, and a Gauss-Hermite reference for
   the nonlinear density model.

Run the benchmarks with:

```bash
python benchmark_analytical.py
```

The script exits non-zero if the expected second-order convergence or
exact-posterior MCMC checks are not met.

---

## 1. Operator conventions

### 1D Poisson

The scalar operator used in `Poisson1D` and in the pipeline is

\[
A_{1D} = \operatorname{tridiag}(1,-2,1) \approx h^2 \frac{d^2}{dx^2}.
\]

The primal right-hand side is multiplied by \(-h^2\), so the discrete equation
is the standard second-order approximation of

\[
-u''(x)=f(x).
\]

The adjoint operator solves

\[
\lambda''(x)=g(x),
\]

with homogeneous Dirichlet boundary conditions.  In the pipeline the stored
operator is \(A_{1D}\) (without the \(1/h^2\) factor), so the adjoint right-hand
side is multiplied by \(h^2\).

### Radial spherical operator

The shared helper `framework_core.spherical_radial_operator(r)` approximates

\[
\Delta_r f = \frac{1}{r^2}\frac{d}{dr}\left(r^2\frac{df}{dr}\right)
\]

on the grid \(r_0=a,\ldots,r_{n-1}=A\).  The unknowns are all nodes except the
outer Dirichlet node:

\[
f_0,\ldots,f_{n-2},\qquad f_{n-1}=f(A)=0.
\]

The primal equation is

\[
\Delta_r \phi = -\rho,
\]

and the adjoint equation is

\[
\Delta_r \lambda = g.
\]

The pipeline computes the adjoint source as \(g = H^T r_{\text{obs}}\), where
\(H\) is the linear observation interpolation matrix.  The sign convention is
consistent with the gradient formulas, e.g. for the density model

\[
\frac{\partial \log L}{\partial \theta}
  = \frac{1}{\sigma_n^2}\lambda^T\frac{\partial \rho}{\partial \theta}.
\]

---

## 2. Forward benchmarks

### 2.1 1D Poisson with sine source

Problem:

\[
-u''(x)=\alpha\sin(\pi x),\qquad u(0)=u(1)=0.
\]

The exact solution is

\[
\boxed{u(x)=\frac{\alpha\sin(\pi x)}{\pi^2}}.
\]

The finite-difference approximation uses central differences at the interior
nodes and exact Dirichlet values at both endpoints, so the global error is
\(O(h^2)\).

### 2.2 Uniform spherical charge

Problem:

\[
\Delta_r\phi(r)=-\rho,\qquad
\phi'(a)=0,\qquad \phi(A)=0,
\]

with constant density

\[
\rho=\frac{Q}{V},\qquad
V=\frac{4}{3}\pi(A^3-a^3).
\]

Let \(F(r)=r^2\phi'(r)\).  Integrating the equation once:

\[
F'(r)=-\rho r^2,\qquad F(a)=a^2\phi'(a)=0,
\]

\[
F(r)=-\rho\frac{r^3-a^3}{3}
  =\rho\frac{a^3-r^3}{3},
\]

so

\[
\phi'(r)=\rho\frac{a^3-r^3}{3r^2}.
\]

Integrating from \(r\) to \(A\) and imposing \(\phi(A)=0\):

\[
\phi(r)=-\int_r^A\phi'(t)\,dt
\]

\[
\boxed{
\phi(r)=\rho\left[
\frac{a^3}{3}\left(\frac{1}{A}-\frac{1}{r}\right)
+\frac{A^2-r^2}{6}
\right]}.
\]

This expression satisfies \(\phi'(a)=0\) and \(\phi(A)=0\) exactly.

### 2.3 Gaussian density model

Density:

\[
\rho(r)=A_0\exp\left(-\frac{(r-r_0)^2}{2\sigma^2}\right),
\]

where \(A_0\) is the density amplitude parameter (called `A` in the code).
The potential solves

\[
\Delta_r\phi=-\rho,\qquad \phi'(a)=0,\qquad \phi(A)=0.
\]

Using the radial Green's function (derived below) gives

\[
\boxed{
\phi(r)=\int_a^A \rho(s)s^2
\left(\frac{1}{\max(r,s)}-\frac{1}{A}\right)\,ds }.
\]

Verification: define

\[
\phi(r)=\int_a^r \rho(s)s^2\left(\frac1r-\frac1A\right)ds
       +\int_r^A \rho(s)s^2\left(\frac1s-\frac1A\right)ds .
\]

Differentiating with Leibniz's rule causes the boundary terms at \(s=r\) to
cancel, leaving

\[
\phi'(r)=-\frac{1}{r^2}\int_a^r\rho(s)s^2\,ds .
\]

Hence \(\phi'(a)=0\), and

\[
\frac{d}{dr}\left(r^2\phi'(r)\right)=-\rho(r)r^2
\quad\Longrightarrow\quad
\frac1{r^2}\frac{d}{dr}\left(r^2\phi'\right)=-\rho(r).
\]

At \(r=A\), the first integral cancels the \(1/A\) part of the second, so
\(\phi(A)=0\).  The reference integral is evaluated with 128-point
Gauss-Legendre quadrature split at \(s=r\) to avoid the kink in
\(1/\max(r,s)\).

---

## 3. Green's functions and adjoint benchmarks

### 3.1 1D adjoint

The adjoint operator solves

\[
\lambda''(x)=g(x),\qquad \lambda(0)=\lambda(1)=0.
\]

For \(-\frac{d^2}{dx^2}\) the Dirichlet Green's function is

\[
G_-(x,s)=\min(x,s)-xs.
\]

Therefore for \(+\frac{d^2}{dx^2}\):

\[
G(x,s)=xs-\min(x,s),
\qquad
\lambda(x)=\int_0^1 G(x,s)g(s)\,ds.
\]

For the manufactured source

\[
g(x)=\sin(\pi x)+\frac12
\]

the exact solution is

\[
\boxed{
\lambda(x)=\frac14(x^2-x)-\frac{\sin(\pi x)}{\pi^2}}.
\]

Indeed \(\lambda''(x)=\frac12+\sin(\pi x)=g(x)\), and
\(\lambda(0)=\lambda(1)=0\).

### 3.2 Spherical adjoint Green's function

For the radial operator with \(\lambda'(a)=0\) and \(\lambda(A)=0\), the
kernel

\[
K(r,s)=\frac{1}{\max(r,s)}-\frac{1}{A}
\]

satisfies

\[
\Delta_r\left(\int_a^A q(s)s^2K(r,s)\,ds\right)=-q(r).
\]

Thus the solution of \(\Delta_r\lambda=g\) is

\[
\boxed{
\lambda(r)=-\int_a^A g(s)s^2K(r,s)\,ds }.
\]

For the constant manufactured source \(g(r)=1\), this integrates in closed
form to

\[
\boxed{
\lambda(r)=-\left[
\frac{a^3}{3}\left(\frac{1}{A}-\frac{1}{r}\right)
+\frac{A^2-r^2}{6}
\right]}.
\]

Note the overall minus sign relative to the forward uniform-density potential:
the forward equation is \(\Delta\phi=-\rho\), while the adjoint benchmark
solves \(\Delta\lambda=+1\).

---

## 4. Boundary discretization fix

The earlier inner-boundary treatment solved the interior system with
\(\phi_0=0\) and then overwrote \(\phi_0=\phi_1\).  That does not enforce the
zero-flux condition in the first finite-volume balance and limits accuracy.

The updated operator introduces the inner boundary node \(r_0=a\) as an
unknown and uses a ghost node \(r_{-1}=a-h\) with

\[
\phi_{-1}=\phi_1
\]

so that

\[
\frac{\phi_1-\phi_{-1}}{2h}=0
\]

approximates \(\phi'(a)=0\) to \(O(h^2)\).  Row 0 of the tridiagonal operator
has coefficients

\[
\beta_0=-\frac{r_{1/2}^2+r_{-1/2}^2}{r_0^2h^2},
\qquad
\gamma_0=-\beta_0,
\qquad
r_{\pm 1/2}=a\pm\frac{h}{2}.
\]

Interior rows use the standard half-point flux coefficients

\[
\alpha_i=\frac{r_{i-1/2}^2}{r_i^2h^2},\quad
\beta_i=-\frac{r_{i+1/2}^2+r_{i-1/2}^2}{r_i^2h^2},\quad
\gamma_i=\frac{r_{i+1/2}^2}{r_i^2h^2},
\]

and the outer node is eliminated via \(\phi(A)=0\).  The adjoint operator is
the transpose of this same matrix on the same unknown set
\((r_0,\ldots,r_{n-2})\).

---

## 5. Exact Gaussian posterior and MCMC benchmark

### 5.1 Analytic posterior

For both scalar models the forward map is linear in the unknown parameter.
Writing the observed unit-parameter solution as

\[
J = H\,u(\theta=1),
\]

the model prediction at the observation locations is \(H u(\theta)=\theta J\).
With a scalar Gaussian prior \(\theta\sim\mathcal N(\mu_0,\sigma_0^2)\) and
Gaussian observation noise \(y=\theta J+\epsilon\),
\(\epsilon\sim\mathcal N(0,\sigma_n^2 I)\), the log posterior is

\[
\log p(\theta\mid y)
= -\frac{(\theta-\mu_0)^2}{2\sigma_0^2}
  -\frac{\|\theta J-y\|^2}{2\sigma_n^2} + \text{const}.
\]

This is exactly Gaussian with precision

\[
\boxed{
\Lambda = \frac{1}{\sigma_0^2} + \frac{J^T J}{\sigma_n^2}
}
\]

and therefore exact posterior mean and standard deviation

\[
\boxed{
\mu = \frac{1}{\Lambda}
\left(\frac{\mu_0}{\sigma_0^2} + \frac{J^T y}{\sigma_n^2}\right),
\qquad
\sigma = \Lambda^{-1/2}.
}
\]

The formula applies to the discrete model (including the linear interpolation
operator \(H\)) without a Laplace approximation.  It is used only for the 1D
Poisson and uniform-charge spherical models, which are linear in
\(\alpha\) and \(Q\) respectively; the density model is nonlinear and is not
part of this MCMC benchmark.

### 5.2 MCMC setup and results

The benchmark uses the same problem defaults as the GUI pipeline:
`n_space = 100`, `n_obs = 20`, SNR = 100, data seed 42.  The true parameter
values are \(\alpha=2\) (1D) and \(Q=1\) (spherical).  Priors and initial
values match the pipeline defaults: \(\mu_0=\sigma_0=1\) for the 1D model and
\(\mu_0=0.5,\ \sigma_0=1\) for the spherical model.

For each model the MAP and Hessian are obtained with `optimize_problem`.  The
random-walk proposal covariance uses the same construction as
`run_mcmc_sampling`,

\[
\Sigma_{\text{proposal}}
= \frac{2.38^2}{d}\,H^{-1},
\]

with eigenvalues of \(H\) floored at \(10^{-8}\); here \(d=1\) and the
negative-log-posterior Hessian equals \(\Lambda\).  Four independent chains
(seeds 42, 43, 44, 45) are run with 1,000 burn-in steps and 5,000 retained
samples each, for 20,000 retained samples per model.  The table reports the
aggregate sample mean and sample standard deviation (`ddof=1`) and the mean
acceptance rate over the chains.

| Model | Exact mean | MCMC mean | \(\lvert\Delta\mu\rvert/\sigma\) | Exact std | MCMC std | \(\lvert\Delta\sigma\rvert/\sigma\) | Acceptance |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1D Poisson | 1.9994831 | 1.9996132 | 0.0291 | 0.0044721 | 0.0044610 | 0.00247 | 0.4425 |
| Spherical Poisson | 0.9992057 | 0.9992708 | 0.0291 | 0.0022361 | 0.0022305 | 0.00247 | 0.4425 |

Pass criteria in `benchmark_analytical.py` are:

- \(|\hat\mu-\mu|/\sigma \le 0.10\),
- \(|\hat\sigma-\sigma|/\sigma \le 0.05\),
- mean acceptance rate in \([0.20, 0.60]\).

Both models pass.  The small \(0.0291\sigma\) mean discrepancy is consistent
with finite-sample Monte Carlo error (the chains are deterministic under the
fixed seeds), and the standard-deviation error is \(0.25\%\).

---

## 6. Marginal likelihood benchmarks

### 6.1 Exact linear-Gaussian marginal likelihood

For the linear models, the observation map is \(H u(\theta)=\theta J\) with
\(J=H u(1)\).  With prior \(\theta\sim\mathcal N(\mu_0,\sigma_0^2)\) and
noise \(\epsilon\sim\mathcal N(0,\sigma_n^2 I)\), the marginal distribution is

\[
y \sim \mathcal N\!\left(\mu_0 J,\; \sigma_n^2 I+\sigma_0^2 J J^T\right).
\]

Hence

\[
\log p(y\mid H)
=
-\frac{n}{2}\log(2\pi)
-\frac12\log\det(\sigma_n^2 I+\sigma_0^2 J J^T)
-\frac12 (y-\mu_0 J)^T
(\sigma_n^2 I+\sigma_0^2 J J^T)^{-1}
(y-\mu_0 J).
\]

Using the matrix-determinant lemma and Sherman-Morrison formula gives the
independent scalar closed form used in `test_model_comparison.py`.  The
pipeline's exact implementation uses the dense \(n\times n\) marginal
covariance; the two agree to round-off.

### 6.2 Laplace approximation

For any model the Laplace approximation is

\[
\log p(D\mid H)
\approx
\log p(D\mid a_{\rm MP},H)
+\log p(a_{\rm MP}\mid H)
+\frac{d}{2}\log(2\pi)
-\frac12\log\det H,
\]

where \(H\) is the Hessian of the negative log posterior at MAP.  The first
term is the best-fit likelihood (BFL); the remaining terms form the Occam
factor.  For the linear models \(H\) equals the posterior precision
\(\Lambda\), so the Laplace approximation is exact up to the numerical
Hessian error.

### 6.3 Results

| Model | Exact/scalar log ML | Laplace log ML | Reference log ML | Difference |
|---|---:|---:|---:|---:|
| 1D Poisson | 97.816031 | 97.816031 | 97.816031 | \(9.5\times10^{-13}\) |
| Spherical Poisson | 86.152472 | 86.152472 | 86.152472 | \(5.4\times10^{-12}\) |
| Density Model | – | 185.422600 | 185.431836 (Gauss-Hermite, 24 nodes) | \(9.24\times10^{-3}\) |

For the linear models the “reference” is the independent scalar closed-form
calculation.  For the density model the reference is a 24-point-per-dimension
Gauss-Hermite quadrature around the Laplace posterior
(\(24^3=13\,824\) evaluations).  The Laplace value is within
\(0.01\) log-ML units (\(\approx 0.9\%\) in marginal likelihood) of that
reference, which is adequate for model comparison.

### 6.4 Synthetic model recovery

`test_model_comparison.py` generates one shared dataset from each true model
and compares all three candidates.  In all tested cases (seeds 42 and 43)
the true model receives posterior probability \(1.0\) to machine precision.

---

## 7. Convergence results

The benchmark uses grids \(n=25,50,100,200,400\).  Error norms are

\[
\|e\|_{L_2}=\sqrt{\frac1n\sum_i e_i^2},
\qquad
\|e\|_{L_\infty}=\max_i|e_i|.
\]

Reported orders are \(\log_2(\|e_{h}\|/\|e_{h/2}\|)\).

### 1D forward

| n | L2 (rms) | order | L∞ | order |
|---:|---:|---:|---:|---:|
| 25 | 2.006e-04 | – | 2.896e-04 | – |
| 50 | 4.860e-05 | 1.99 | 6.939e-05 | 2.00 |
| 100 | 1.196e-05 | 1.99 | 1.700e-05 | 2.00 |
| 200 | 2.969e-06 | 2.00 | 4.209e-06 | 2.00 |
| 400 | 7.393e-07 | 2.00 | 1.047e-06 | 2.00 |

### Spherical uniform forward

| n | L2 (rms) | order | L∞ | order |
|---:|---:|---:|---:|---:|
| 25 | 1.031e-04 | – | 3.908e-04 | – |
| 50 | 2.349e-05 | 2.07 | 1.056e-04 | 1.83 |
| 100 | 5.489e-06 | 2.07 | 2.660e-05 | 1.96 |
| 200 | 1.321e-06 | 2.04 | 6.626e-06 | 1.99 |
| 400 | 3.238e-07 | 2.02 | 1.651e-06 | 2.00 |

### Density forward (quadrature reference)

| n | L2 (rms) | order | L∞ | order |
|---:|---:|---:|---:|---:|
| 25 | 8.442e-07 | – | 1.403e-06 | – |
| 50 | 2.006e-07 | 2.01 | 3.296e-07 | 2.03 |
| 100 | 4.900e-08 | 2.00 | 8.038e-08 | 2.01 |
| 200 | 1.212e-08 | 2.00 | 1.988e-08 | 2.00 |
| 400 | 3.013e-09 | 2.00 | 4.943e-09 | 2.00 |

### 1D adjoint

| n | L2 (rms) | order | L∞ | order |
|---:|---:|---:|---:|---:|
| 25 | 1.003e-04 | – | 1.448e-04 | – |
| 50 | 2.430e-05 | 1.99 | 3.470e-05 | 2.00 |
| 100 | 5.982e-06 | 1.99 | 8.502e-06 | 2.00 |
| 200 | 1.484e-06 | 2.00 | 2.104e-06 | 2.00 |
| 400 | 3.697e-07 | 2.00 | 5.234e-07 | 2.00 |

### Spherical adjoint

| n | L2 (rms) | order | L∞ | order |
|---:|---:|---:|---:|---:|
| 25 | 4.316e-07 | – | 1.635e-06 | – |
| 50 | 9.832e-08 | 2.07 | 4.419e-07 | 1.83 |
| 100 | 2.297e-08 | 2.07 | 1.113e-07 | 1.96 |
| 200 | 5.528e-09 | 2.04 | 2.773e-08 | 1.99 |
| 400 | 1.355e-09 | 2.02 | 6.909e-09 | 2.00 |

All cases show second-order convergence in both norms.
