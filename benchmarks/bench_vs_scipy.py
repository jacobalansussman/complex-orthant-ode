#!/usr/bin/env python3
"""
Benchmark: holonomic-gradient Pfaffian ODE vs. scipy.stats.multivariate_normal.cdf
==================================================================================
1. Real equicorrelated orthant probabilities, d = 4, 6, 8, 10 and rho = 0.5, 0.99,
   0.9999, against a 1D exact integral (split at z = 0, where the integrand has a
   step for rho near 1; an unsplit `quad` is wrong by ~1e-5 at rho = 0.9999).
2. rho = 1 - 1e-12 at d = 4 via the mpmath backend (float64 SciPy cannot factor it).
3. Complex oscillatory integrals Phi_d(eps I - i Omega): timing and agreement
   between the fixed-step and adaptive integrators.  (Correctness against
   independent quadrature is established in tests/test_solver.py.)

SciPy's Genz/QMC integrator is the standard Python tool, which is why it is the
baseline here; it is not the most accurate method available for d <= 12.  The
exact R implementations `hgm::hgm.ncorthant` (same algorithm as this package)
and `mvtnorm::pmvnorm(algorithm = Miwa())` would be the fairer comparison.

Output is a Markdown table; paste it into the README together with the printed
platform line.
"""

import math
import platform
import time

import numpy as np
import scipy
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm

from complex_orthant_ode import orthant_integral_complex, orthant_prob_mp, orthant_prob_real


def exact_equicorr(d: int, rho: float) -> float:
    c = math.sqrt(rho / (1.0 - rho))
    f = lambda z: (norm.cdf(c * z) ** d) * norm.pdf(z)
    lo, _ = quad(f, -12.0, 0.0, epsabs=1e-15, epsrel=1e-14, limit=400)
    hi, _ = quad(f, 0.0, 12.0, epsabs=1e-15, epsrel=1e-14, limit=400)
    return lo + hi


def timed(fn, repeat=3):
    best = math.inf
    for _ in range(repeat):
        t0 = time.perf_counter()
        val = fn()
        best = min(best, time.perf_counter() - t0)
    return val, best * 1000.0


def main():
    print(f"Platform: {platform.platform()} ({platform.machine()}), Python {platform.python_version()}, "
          f"NumPy {np.__version__}, SciPy {scipy.__version__}\n")

    print("### 1. Real equicorrelated orthant probabilities (absolute error vs exact; best of 3 timings)\n")
    print("| d | rho | SciPy default | SciPy abseps=1e-10, maxpts=1e6 | ODE RK4, 60 steps | ODE DOP853 (default) |")
    print("|---:|---:|---|---|---|---|")
    for d in (4, 6, 8, 10):
        orthant_prob_real(np.eye(d), adaptive=False, n_steps=2)   # warm plan cache
        for rho in (0.5, 0.99, 0.9999):
            exact = exact_equicorr(d, rho)
            Sigma = (1.0 - rho) * np.eye(d) + rho * np.ones((d, d))
            sp_def, t_def = timed(lambda: multivariate_normal.cdf(np.zeros(d), mean=np.zeros(d), cov=Sigma))
            sp_hi, t_hi = timed(lambda: multivariate_normal.cdf(np.zeros(d), mean=np.zeros(d), cov=Sigma,
                                                                abseps=1e-10, releps=1e-10, maxpts=1_000_000))
            rk4, t_rk4 = timed(lambda: orthant_prob_real(Sigma, adaptive=False, n_steps=60))
            ad, t_ad = timed(lambda: orthant_prob_real(Sigma, adaptive=True))
            print(f"| {d} | {rho:g} | {abs(sp_def - exact):.1e} ({t_def:.0f} ms) | {abs(sp_hi - exact):.1e} ({t_hi:.0f} ms) "
                  f"| {abs(rk4 - exact):.1e} ({t_rk4:.0f} ms) | {abs(ad - exact):.1e} ({t_ad:.0f} ms) |")

    print("\n### 2. d = 4, rho = 1 - 1e-12 (mpmath backend)\n")
    import mpmath as mp
    d = 4
    Sigma_f64 = 1e-12 * np.eye(d) + (1.0 - 1e-12) * np.ones((d, d))
    try:
        multivariate_normal.cdf(np.zeros(d), mean=np.zeros(d), cov=Sigma_f64)
        sp_msg = "returned a value"
    except Exception as e:
        sp_msg = f"raised {type(e).__name__}"
    with mp.workdps(45):
        eps = mp.mpf("1e-12")
        rho_mp = mp.mpf(1) - eps
        c = mp.sqrt(rho_mp / eps)
        phi = lambda x: mp.mpf("0.5") * mp.erfc(-x / mp.sqrt(2))
        pdf = lambda x: mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)
        exact_mp = mp.quad(lambda z: (phi(c * z) ** d) * pdf(z), [-10, -1e-4, 0, 1e-4, 10])
        Sigma_mp = [[mp.mpf(1) if i == j else rho_mp for j in range(d)] for i in range(d)]
        t0 = time.perf_counter()
        ode_mp = orthant_prob_mp(Sigma_mp, dps=45, n_steps=200)
        t_mp = (time.perf_counter() - t0) * 1000
        err_mp = float(abs(ode_mp - exact_mp))
    print(f"- SciPy default: {sp_msg}")
    print(f"- exact (45 digits): {mp.nstr(exact_mp, 20)}")
    print(f"- `orthant_prob_mp(dps=45, n_steps=200)`: {mp.nstr(ode_mp, 20)}, error {err_mp:.1e}, {t_mp:.0f} ms")

    print("\n### 3. Complex oscillatory integrals Phi_d(eps I - i Omega), Omega dense random\n")
    print("| d | eps | DOP853 time | RK4-60 time | rel. diff RK4-60 vs DOP853 |")
    print("|---:|---:|---|---|---|")
    rng = np.random.default_rng(42)
    for d in (4, 6, 8, 10):
        B = rng.normal(size=(d, d))
        Om = (B + B.T) / (2.0 * math.sqrt(d)) + 1.5 * np.eye(d)
        for eps_val in (1e-2, 1e-10):
            A = eps_val * np.eye(d) - 1j * Om
            v_ad, t_ad = timed(lambda: orthant_integral_complex(A, adaptive=True)[0])
            v_rk, t_rk = timed(lambda: orthant_integral_complex(A, adaptive=False, n_steps=60)[0])
            print(f"| {d} | {eps_val:.0e} | {t_ad:.0f} ms | {t_rk:.0f} ms | {abs(v_rk - v_ad) / abs(v_ad):.1e} |")


if __name__ == "__main__":
    main()
