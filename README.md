# `complex-orthant-ode`

A lightweight, deterministic Python/NumPy solver for **high-precision real multivariate normal orthant probabilities** and **complex / oscillatory Fresnel Gaussian orthant integrals** in moderate dimensions ($d \le 12$), powered by a batched 3D-NumPy **Plackett/Schläfli Pfaffian ODE** (Holonomic Gradient Method).

## What It Solves

1. **Real Multivariate Normal Orthant Probabilities (`orthant_prob_real`):**
   $$P(X_1 \ge 0, \dots, X_d \ge 0), \qquad X \sim \mathcal{N}(0, \Sigma)$$
   Integrates along the **Riemannian SPD geodesic** $\Sigma(t) = U \Lambda^t U^\top$ ($A(t) = U \Lambda^{-t} U^\top$, $t \in [0, 1]$), spreading eigenvalue conditioning uniformly across $[0, 1]$ and inverting all $\binom{d}{m}$ submatrices per subset size in a single batched LAPACK call.
2. **Complex / Oscillatory / Indefinite Fresnel Orthant Integrals (`orthant_integral_complex`):**
   $$\Phi_d(A) = \int_{\mathbb{R}_{\ge 0}^d} e^{-\pi x^\top A x}\,dx, \qquad \mathrm{Re}(A) \succ 0$$
   Runs in $O(d^2 2^d \cdot \text{steps})$ time **completely independent of $\epsilon = \lambda_{\min}(\mathrm{Re}(A))$** down to $\epsilon = 10^{-10}$, even when $\mathrm{Im}(A)$ is indefinite—completely immune to the numerical sign problem that destroys Monte Carlo.
3. **Arbitrary-Precision Backend (`orthant_prob_mp`, `orthant_integral_complex_mp`):**
   Optional `mpmath` solver for extreme near-singular correlations (e.g. $\rho = 1 - 10^{-12}$, where float64 `scipy.stats.multivariate_normal.cdf` raises `LinAlgError`) or 25+ decimal digits of precision.

## Live Benchmarks vs. `scipy.stats.multivariate_normal.cdf`

Measured on Linux x86_64 (`NumPy 2.4.6`, `SciPy 1.16.3`) via `python3 benchmarks/bench_vs_scipy.py` against 16-digit exact 1D Gauss–Hermite ground truth:

### 1. Real Equicorrelated Orthant Probabilities ($d = 4, 6, 8, 10$)

| $d$ | $\rho$ | SciPy default | SciPy (`abseps=1e-10, 1M pts`) | `orthant_prob_real` (RK4-60) | Speedup & Accuracy vs. SciPy `1e-10` |
|---:|---:|---|---|---|---:|
| **4** | `0.5` | `2.35e-06` (10.8 ms) | `1.43e-08` (353.9 ms) | **`4.47e-12` (32.3 ms)** | **11× faster, 3,200× more accurate** |
| **4** | `0.99` | `2.46e-06` (10.6 ms) | `4.67e-09` (389.8 ms) | **`3.24e-10` (32.1 ms)** | **12× faster, 14× more accurate** |
| **4** | `0.9999` | `6.49e-07` (23.9 ms) | `1.83e-07` (391.0 ms) | **`3.15e-09` (32.0 ms)** | **12× faster, 58× more accurate** |
| **6** | `0.5` | `3.52e-06` (32.7 ms) | `3.94e-07` (625.0 ms) | **`1.00e-11` (56.3 ms)** | **11× faster, 39,400× more accurate** |
| **6** | `0.99` | `2.34e-06` (54.5 ms) | `1.28e-07` (686.0 ms) | **`1.32e-09` (56.1 ms)** | **12× faster, 97× more accurate** |
| **8** | `0.5` | `2.71e-06` (56.6 ms) | `1.71e-08` (802.0 ms) | **`2.94e-11` (119.1 ms)** | **6.7× faster, 580× more accurate** |
| **8** | `0.99` | `1.63e-06` (98.9 ms) | `2.16e-07` (881.0 ms) | **`2.40e-09` (120.7 ms)** | **7.3× faster, 90× more accurate** |
| **10** | `0.5` | `4.21e-06` (142.3 ms) | `1.87e-07` (885.9 ms) | **`4.33e-12` (358.5 ms)** | **2.5× faster, 43,200× more accurate** |
| **10** | `0.99` | `1.12e-06` (328.6 ms) | `5.58e-07` (974.8 ms) | **`6.86e-09` (357.3 ms)** | **2.7× faster, 81× more accurate** |
| **10** | `0.9999` | `1.37e-06` (334.3 ms) | `2.92e-06` (994.1 ms) | **`5.08e-07` (357.1 ms)** | **2.8× faster, 5.7× more accurate** |

- **Extreme near-singular conditioning ($d = 4, \rho = 1 - 10^{-12}$):** Default `scipy.stats.multivariate_normal.cdf` raises `LinAlgError`, while `orthant_prob_mp(Sigma, dps=45, n_steps=200)` achieves **`1.42e-09`** error against 45-digit exact truth.

### 2. Complex Oscillatory Fresnel Integrals $\Phi_d(\epsilon I - i\Omega)$ (Unsupported by SciPy)

| $d$ | $\epsilon = 10^{-2}$ (time / conv) | $\epsilon = 10^{-10}$ (time / conv) |
|---:|---|---|
| **4** | `31.4 ms` / `1.15e-08` | `31.3 ms` / `1.21e-08` |
| **6** | `56.0 ms` / `1.03e-08` | `68.9 ms` / `1.03e-08` |
| **8** | `135.7 ms` / `3.40e-09` | `161.8 ms` / `3.32e-09` |
| **10** | `496.1 ms` / `2.03e-08` | `487.2 ms` / `2.08e-08` |

## Installation & Quick Start

```bash
pip install git+https://github.com/jacobalansussman/complex-orthant-ode.git
# Optional mpmath & scipy extras:
pip install "complex-orthant-ode[mp,scipy] @ git+https://github.com/jacobalansussman/complex-orthant-ode.git"
```

```python
import numpy as np
from complex_orthant_ode import orthant_prob_real, orthant_integral_complex

# 1. High-precision real orthant probability P(X >= 0)
d = 6
Sigma = 0.01 * np.eye(d) + 0.99 * np.ones((d, d))
p = orthant_prob_real(Sigma, n_steps=60)

# 2. Complex / oscillatory Fresnel orthant integral (eps = 1e-10)
Omega = np.array([
    [1.6, 0.5, -0.3, 0.4],
    [0.5, 1.4, 0.6, -0.2],
    [-0.3, 0.6, 1.3, 0.5],
    [0.4, -0.2, 0.5, 1.2],
])
phi, P_norm = orthant_integral_complex(1e-10 * np.eye(4) - 1j * Omega, n_steps=100)
```

## Limitations & Scope

- **Dimension scaling:** The Pfaffian ODE tracks $2^{d-1}$ subset states, so it excels for **$d \le 12$** (and up to ~$d = 14$ with higher RAM/time). For high dimensions ($d > 16$) on non-oscillatory real problems, quasi-Monte Carlo (Genz/SciPy) remains the right tool.
- **Centered orthants:** Current API evaluates the centered orthant $x \ge 0$ (arbitrary upper/lower rectangle bounds require the full $2^d$ non-centered holonomic system).

## Origin & References

Originated as a surprising continuous-vs-discrete control experiment in our Lean 4 cryptanalytic barrier study ([`ec-dlog-lhalf2-lean`](https://github.com/jacobalansussman/ec-dlog-lhalf2-lean)): whereas discrete $d$-dimensional orthant partial theta sums suffer an unavoidable $(\log(1/\epsilon))^d$ barrier, the continuous complex Gaussian orthant integral obeys a closed $2^{d-1}$-rank Plackett (1954) / Schläfli / Holonomic Gradient Method Pfaffian ODE whose complexity is independent of $\epsilon$.

## License

Apache License 2.0 (`LICENSE`).
