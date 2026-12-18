# complex-orthant-ode

Real and complex Gaussian orthant integrals in moderate dimension (d ≲ 12) by
integrating the Plackett / holonomic-gradient Pfaffian ODE. Pure NumPy, with
optional SciPy (adaptive integrator) and mpmath (arbitrary precision) backends.

```bash
pip install complex-orthant-ode            # NumPy only (fixed-step RK4)
pip install "complex-orthant-ode[scipy,mp]" # + adaptive DOP853, + mpmath backend
```

```python
import numpy as np
from complex_orthant_ode import orthant_prob_real, orthant_integral_complex

# P(X_1 >= 0, ..., X_6 >= 0),  X ~ N(0, Sigma)
Sigma = 0.01 * np.eye(6) + 0.99 * np.ones((6, 6))
p = orthant_prob_real(Sigma)                     # DOP853 if SciPy is installed, else RK4

# Phi_4(A) = int_{x >= 0} exp(-pi x^T A x) dx  for complex symmetric A, Re(A) > 0
Omega = np.array([[1.6, 0.5, -0.3, 0.4],
                  [0.5, 1.4, 0.6, -0.2],
                  [-0.3, 0.6, 1.3, 0.5],
                  [0.4, -0.2, 0.5, 1.2]])
phi, P = orthant_integral_complex(1e-10 * np.eye(4) - 1j * Omega)
# phi = Phi_4(A);  P = sqrt(det A) * Phi_4(A)  (the "orthant probability" factor)
```

## What it computes

| Function | Quantity | Backend |
|---|---|---|
| `orthant_prob_real(cov)` | P(X ≥ 0), X ~ N(0, cov) | float64 |
| `orthant_integral_complex(A)` | Φ_d(A) = ∫_{ℝ≥0^d} e^{−π xᵀAx} dx, A complex symmetric with Re(A) ≻ 0; also returns √det(A)·Φ_d(A) | float64 |
| `orthant_prob_mp(cov, dps=…)` | as above | mpmath |
| `orthant_integral_complex_mp(A, dps=…)` | as above | mpmath |

Common keyword arguments: `adaptive` (`None` → DOP853 if SciPy is importable,
else RK4; `True`/`False` to force), `n_steps` (RK4 step count, default 60 real /
80 complex), `rtol`, `atol` (DOP853 tolerances, default 1e-11 / 1e-13).

**Scope.** Only the *centered* orthant x ≥ 0 is supported (arbitrary
rectangles need the 2^d non-centered system). The ODE state has 2^(d−1)
components and each right-hand side costs O(d² 2^d), so d ≤ 12 is comfortable
(d = 12 ≈ 0.5 s) and d ≈ 14–15 is the practical limit. For larger d, or for
non-centered problems, use SciPy's Genz quasi-Monte Carlo
(`scipy.stats.multivariate_normal.cdf`) or the R packages below.

## Method

For X ~ N(0, Σ) let P_J(Σ) be the orthant probability of the marginal on the
index set J. Plackett (1954) showed that along any path Σ(t),

  dP_J/dt = (1/2π) Σ_{a<b∈J} c_ab(t) · P_{J∖{a,b}},

with coefficients c_ab built from the 2×2 marginal covariances of Σ_J(t) and
their derivatives. Koyama and Takemura (2015) identified this as the holonomic
gradient method for orthant probabilities and showed how to integrate it
stably; this package implements the same closed system of rank 2^(d−1):

* **Real case.** The path is the SPD geodesic Σ(t) = U Λ^t Uᵀ from the identity
  to the correlation matrix, which spreads the conditioning evenly over t.
  All principal submatrices of a given size are inverted in one batched LAPACK
  call.
* **Complex case.** The input is first rescaled by a real diagonal congruence
  to unit-modulus diagonal, then the system is integrated along the straight
  line from I to the rescaled matrix. Every coefficient is analytic on the set
  of complex symmetric matrices with positive-definite real part, and the only
  square root, √det(Σ_ab), never meets its branch cut there (all eigenvalues of
  such a matrix, of its inverse, and of their principal submatrices lie in the
  open right half-plane, so a 2×2 determinant has argument in (−π, π)). The
  branch of √det(A) is fixed the same way. Consequently ε = λ_min(Re A) does not
  enter the cost: ε = 1e−10 takes the same time as ε = 1. (What *does* govern
  the step count is how close the principal submatrices of Im(A) come to being
  singular; see the tests for a dense indefinite d = 5 example.)

## Accuracy and speed

`python benchmarks/bench_vs_scipy.py`, macOS arm64, Python 3.12, NumPy 2.5.5,
SciPy 1.18.1. Absolute error against the exact 1D integral for the
equicorrelated model (the integral is split at z = 0; an unsplit `quad` is
itself wrong by ~1e−5 at ρ = 0.9999, which is why an earlier version of this
table omitted those rows). Timings are best of three.

| d | ρ | SciPy default | SciPy abseps=1e-10, maxpts=1e6 | ODE RK4, 60 steps | ODE DOP853 (default) |
|---:|---:|---|---|---|---|
| 4 | 0.5 | 1.2e-06 (1 ms) | 5.0e-08 (81 ms) | 4.5e-12 (8 ms) | 1.9e-13 (3 ms) |
| 4 | 0.99 | 3.2e-06 (1 ms) | 3.5e-08 (98 ms) | 3.2e-10 (8 ms) | 3.6e-13 (7 ms) |
| 4 | 0.9999 | 4.4e-06 (5 ms) | 3.5e-08 (86 ms) | 3.2e-09 (8 ms) | 6.5e-12 (9 ms) |
| 6 | 0.5 | 2.9e-06 (5 ms) | 1.7e-07 (149 ms) | 1.0e-11 (14 ms) | 6.3e-14 (6 ms) |
| 6 | 0.99 | 4.6e-06 (14 ms) | 5.7e-08 (177 ms) | 1.3e-09 (14 ms) | 2.3e-12 (13 ms) |
| 6 | 0.9999 | 5.4e-07 (18 ms) | 5.5e-07 (153 ms) | 1.4e-08 (14 ms) | 1.9e-11 (16 ms) |
| 8 | 0.5 | 2.6e-06 (14 ms) | 5.3e-08 (200 ms) | 2.9e-11 (33 ms) | 2.2e-13 (17 ms) |
| 8 | 0.99 | 3.4e-06 (25 ms) | 1.0e-06 (233 ms) | 2.4e-09 (33 ms) | 1.2e-12 (34 ms) |
| 8 | 0.9999 | 2.8e-06 (33 ms) | 7.1e-07 (199 ms) | 2.3e-08 (33 ms) | 1.2e-11 (42 ms) |
| 10 | 0.5 | 1.3e-06 (36 ms) | 5.3e-07 (235 ms) | 4.3e-12 (107 ms) | 5.0e-13 (55 ms) |
| 10 | 0.99 | 9.0e-06 (90 ms) | 2.7e-07 (267 ms) | 6.9e-09 (108 ms) | 7.2e-13 (100 ms) |
| 10 | 0.9999 | 4.6e-06 (52 ms) | 3.0e-07 (228 ms) | 5.9e-08 (109 ms) | 5.7e-11 (126 ms) |

At d = 4, ρ = 1 − 1e−12, float64 `multivariate_normal.cdf` raises `LinAlgError`;
`orthant_prob_mp(dps=45, n_steps=200)` returns 0.49999959076… with error
1.4e−9 in about 1 s.

Read the table for what it is: SciPy's integrator is quasi-Monte Carlo and is
the right tool for d ≫ 12 and for non-centered problems, but it is not the most
accurate method available at these dimensions. The exact R implementations
`hgm::hgm.ncorthant` (same algorithm as here, non-centered included) and
`mvtnorm::pmvnorm(algorithm = Miwa())` are the fairer comparison; we are not
aware of an exact orthant solver on PyPI, which is the gap this package fills.

The mpmath backends use fixed-step RK4, so their error is ∝ `n_steps`⁻⁴; `dps`
only controls round-off. They are for ill-conditioned inputs that float64
cannot factor, not for cheap 30-digit answers.

## How the complex solver was verified

The test suite checks `orthant_integral_complex` against references that share
no code with it:

* d = 2: mpmath quadrature of (1/2π)∫₀^{π/2} dθ / q(θ) with breakpoints at the
  zeros of Im q, for positive-definite and indefinite Im(A) and
  ε = 1e−2, 1e−6, 1e−10 (agreement ~1e−10 at every ε; the true value changes
  by ~1e−5 between ε = 1e−2 and the ε → 0 limit, so this is not a frozen
  answer).
* d = 3, 4: tensor Gauss–Legendre quadrature of Γ(d/2)/(2π^{d/2}) ∫ q^{−d/2} dS
  over the spherical orthant (agreement better than 1e−9).
* d = 4 block-diagonal with two indefinite 2×2 blocks at ε = 1e−10, against
  the product of the d = 2 references.
* real SPD input at four different overall scales, against
  `orthant_prob_real` / √det A (this is the case that exposed the scale
  sensitivity fixed in 0.2.0).
* the identities Φ(DAD) = Φ(A)/det D and invariance of √det(A)·Φ(A) under real
  diagonal D.

The real solver is checked against the d = 1, 2, 3 closed forms, exact 1D
integrals for equicorrelated and one-factor (non-equicorrelated) covariances up
to d = 9 including condition number > 1e6, and scale invariance.

## Relation to prior work

* R. L. Plackett, *A reduction formula for normal multivariate integrals*,
  Biometrika 41 (1954) 351–360.
* T. Koyama, A. Takemura, *Calculation of orthant probabilities by the
  holonomic gradient method*, Japan J. Indust. Appl. Math. 32 (2015) 187–204,
  [arXiv:1211.6822](https://arxiv.org/abs/1211.6822). R implementation:
  [`hgm`](https://cran.r-project.org/package=hgm), function `hgm.ncorthant`.
* T. Miwa, A. J. Hayter, S. Kuriki, *The evaluation of general non-centred
  orthant probabilities*, J. R. Statist. Soc. B 65 (2003) 223–234; in
  [`mvtnorm`](https://cran.r-project.org/package=mvtnorm) as `Miwa()`.
* A. Genz, F. Bretz, *Computation of Multivariate Normal and t Probabilities*,
  Springer (2009); the algorithm behind `scipy.stats.multivariate_normal.cdf`.

The real-case algorithm is Plackett's recurrence in the form given by Koyama
and Takemura. This package contributes a vectorised NumPy implementation, the
SPD-geodesic path, and the extension to complex symmetric matrices with
positive-definite real part. We have not found a published treatment of the
complex case, but have not searched exhaustively; pointers are welcome.

## Changelog

**0.2.0**

* Works on Python 3.9 (`int.bit_count` was used despite `requires-python >= 3.9`).
* Complex solver: real diagonal rescaling to unit-modulus diagonal removes a
  dependence of the error on the overall scale of A (previously up to ~1e−3
  relative for badly scaled real input); `sqrt(det A)` is now computed on the
  continuous branch from an LU factorisation plus eigenvalue winding number
  instead of a Simpson rule along the path.
* Adaptive DOP853 is the default for both solvers when SciPy is importable
  (`adaptive=None`); it is faster and typically 100× more accurate than RK4-60.
* Inputs are validated: non-square, non-symmetric, non-finite, non-positive-
  definite (real) or Re(A) not positive-definite (complex) raise `ValueError`.
* Benchmark reference integral split at z = 0 (previous reference was wrong by
  ~1e−5 at ρ = 0.9999); all rows reported.
* Test suite rewritten around independent references (see above).

**0.1.0** Initial release.

## License

Apache License 2.0.
