#!/usr/bin/env python3
"""
Reproducible Benchmark: Batched Plackett/Schläfli Pfaffian ODE vs. SciPy
========================================================================
Benchmarks `complex_orthant_ode` against `scipy.stats.multivariate_normal.cdf` on:
1. Real equicorrelated orthant probabilities (d = 4, 6, 8, 10) vs. 16-digit exact truth,
2. Extreme near-singular covariance rho = 1 - 1e-12 via `orthant_prob_mp` (where SciPy crashes),
3. Complex / oscillatory Fresnel orthant integrals down to eps = 1e-10 (unsupported by SciPy).
"""

import math
import time
import numpy as np
from scipy.integrate import quad
from scipy.stats import multivariate_normal, norm

from complex_orthant_ode import (
    orthant_prob_real,
    orthant_integral_complex,
    orthant_prob_mp,
)


def exact_equicorr(d: int, rho: float) -> float:
    c = math.sqrt(rho / (1.0 - rho))
    val, _ = quad(lambda z: (norm.cdf(c * z) ** d) * norm.pdf(z), -12.0, 12.0, epsabs=1e-14, epsrel=1e-14, limit=200)
    return float(val)


def main():
    print("=== 1. Real Orthant Probabilities: Batched SPD-Geodesic ODE vs. SciPy ===")
    # Warm up plan cache
    for d in (4, 6, 8, 10):
        orthant_prob_real(np.eye(d), n_steps=2)

    for d in (4, 6, 8, 10):
        print(f"\n--- d = {d} (ODE state size 2^(d-1) = {2**(d-1)}) ---")
        for rho in (0.5, 0.99, 0.9999):
            exact = exact_equicorr(d, rho)
            Sigma = (1.0 - rho) * np.eye(d) + rho * np.ones((d, d))

            t0 = time.perf_counter()
            sp_def = multivariate_normal.cdf(np.zeros(d), mean=np.zeros(d), cov=Sigma)
            t_sp_def = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            sp_hi = multivariate_normal.cdf(
                np.zeros(d), mean=np.zeros(d), cov=Sigma,
                abseps=1e-10, releps=1e-10, maxpts=1_000_000,
            )
            t_sp_hi = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            ode_rk4 = orthant_prob_real(Sigma, n_steps=60)
            t_rk4 = (time.perf_counter() - t0) * 1000

            print(
                f"rho={rho:<6g} | "
                f"SciPy(def): {abs(sp_def - exact):.2e} ({t_sp_def:5.1f} ms) | "
                f"SciPy(1e-10,1M): {abs(sp_hi - exact):.2e} ({t_sp_hi:6.1f} ms) | "
                f"Batched-ODE(60): {abs(ode_rk4 - exact):.2e} ({t_rk4:5.1f} ms)"
            )

    print("\n=== 2. Extreme Near-Singular Covariance (d = 4, rho = 1 - 1e-12) via mpmath ===")
    import mpmath as mp

    d = 4
    Sigma_f64 = 1e-12 * np.eye(d) + (1.0 - 1e-12) * np.ones((d, d))
    try:
        multivariate_normal.cdf(np.zeros(d), mean=np.zeros(d), cov=Sigma_f64)
        sp_msg = "succeeded"
    except Exception as e:
        sp_msg = f"CRASH ({type(e).__name__})"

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
    print(f"SciPy default: {sp_msg}")
    print(f"mpmath exact (45 dps): {mp.nstr(exact_mp, 20)}")
    print(f"ODE mpmath (45 dps)  : {mp.nstr(ode_mp, 20)} | err={err_mp:.2e} ({t_mp:.1f} ms)")

    print("\n=== 3. Complex Oscillatory Fresnel Orthant Integrals Phi_d(eps*I - i*Omega) ===")
    rng = np.random.default_rng(42)
    for d in (4, 6, 8, 10):
        B = rng.normal(size=(d, d))
        Om = (B + B.T) / (2.0 * math.sqrt(d)) + 1.5 * np.eye(d)
        for eps_val in (1e-2, 1e-10):
            A = eps_val * np.eye(d) - 1j * Om
            t0 = time.perf_counter()
            v1, _ = orthant_integral_complex(A, n_steps=60)
            t1 = (time.perf_counter() - t0) * 1000
            v2, _ = orthant_integral_complex(A, n_steps=120)
            rel_conv = abs(v1 - v2) / abs(v2)
            print(f"d={d:2d} eps={eps_val:.0e} | Phi_d={v2.real:+.10f}{v2.imag:+.10f}j | conv={rel_conv:.2e} | time(60)={t1:6.1f} ms")


if __name__ == "__main__":
    main()
