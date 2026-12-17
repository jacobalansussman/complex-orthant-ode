import cmath
import math
import numpy as np
import pytest

from complex_orthant_ode import (
    orthant_prob_real,
    orthant_integral_complex,
    orthant_prob_mp,
    orthant_integral_complex_mp,
)


def _exact_equicorr(d: int, rho: float) -> float:
    from scipy.integrate import quad
    from scipy.stats import norm

    c = math.sqrt(rho / (1.0 - rho))
    val, _ = quad(lambda z: (norm.cdf(c * z) ** d) * norm.pdf(z), -12.0, 12.0, epsabs=1e-14, epsrel=1e-14, limit=200)
    return float(val)


def test_real_small_dimensions():
    assert orthant_prob_real([[3.0]]) == 0.5
    # d=2 exact arcsin formula
    rho = 0.6
    Sigma2 = np.array([[4.0, 2.0 * 3.0 * rho], [2.0 * 3.0 * rho, 9.0]])
    expected = 0.25 + math.asin(rho) / (2.0 * math.pi)
    assert abs(orthant_prob_real(Sigma2) - expected) < 1e-14


@pytest.mark.parametrize("d,rho,tol", [
    (3, 0.5, 1e-11),
    (4, 0.5, 1e-11),
    (4, 0.99, 1e-9),
    (5, 0.5, 1e-10),
    (6, 0.5, 1e-10),
    (6, 0.99, 1e-8),
])
def test_real_equicorrelated_accuracy(d, rho, tol):
    Sigma = (1.0 - rho) * np.eye(d) + rho * np.ones((d, d))
    val = orthant_prob_real(Sigma, n_steps=60)
    ref = _exact_equicorr(d, rho)
    assert abs(val - ref) < tol


def test_real_adaptive_dop853():
    d, rho = 4, 0.9999
    Sigma = (1.0 - rho) * np.eye(d) + rho * np.ones((d, d))
    val = orthant_prob_real(Sigma, adaptive=True, rtol=1e-11, atol=1e-12)
    ref = _exact_equicorr(d, rho)
    assert abs(val - ref) < 1e-10


def test_real_scale_invariance():
    rng = np.random.default_rng(7)
    B = rng.normal(size=(5, 5))
    Sigma = B @ B.T + 0.5 * np.eye(5)
    scales = np.diag([0.1, 2.5, 10.0, 0.03, 7.0])
    v1 = orthant_prob_real(Sigma, n_steps=60)
    v2 = orthant_prob_real(scales @ Sigma @ scales, n_steps=60)
    assert abs(v1 - v2) < 1e-13


def test_complex_d2_polar_and_indefinite():
    Om_pd = np.array([[1.3, 0.7], [0.7, 0.9]])
    Om_indef = np.array([[1.3, 0.7], [0.7, -0.9]])

    def phi2_polar(A, N=4000):
        th = (np.arange(N) + 0.5) * (math.pi / (2.0 * N))
        c, s = np.cos(th), np.sin(th)
        q = A[0, 0] * c * c + 2.0 * A[0, 1] * c * s + A[1, 1] * s * s
        return complex(np.sum(1.0 / q) * (math.pi / (2.0 * N)) / (2.0 * math.pi))

    for Om in (Om_pd, Om_indef):
        A = 0.05 * np.eye(2) - 1j * Om
        phi_ode, _ = orthant_integral_complex(A, n_steps=100)
        ref = phi2_polar(A)
        assert abs(phi_ode - ref) / abs(ref) < 1e-7

    # Deep oscillatory eps = 1e-10 indefinite matrix
    A_deep = 1e-10 * np.eye(2) - 1j * Om_indef
    v1, _ = orthant_integral_complex(A_deep, n_steps=100)
    v2, _ = orthant_integral_complex(A_deep, n_steps=200)
    assert abs(v1 - v2) / abs(v2) < 1e-8


def test_complex_d4_eps_independence():
    Om4 = np.array([
        [1.6, 0.5, -0.3, 0.4],
        [0.5, 1.4, 0.6, -0.2],
        [-0.3, 0.6, 1.3, 0.5],
        [0.4, -0.2, 0.5, 1.2],
    ])
    for eps in (1e-2, 1e-6, 1e-10):
        A = eps * np.eye(4) - 1j * Om4
        v1, _ = orthant_integral_complex(A, n_steps=100)
        v2, _ = orthant_integral_complex(A, n_steps=200)
        assert abs(v1 - v2) / abs(v2) < 1e-7


def test_mpmath_extreme_conditioning():
    import mpmath as mp

    # d=4, rho = 1 - 1e-12 (where float64 SciPy default crashes!)
    d = 4
    with mp.workdps(45):
        eps = mp.mpf("1e-12")
        rho = mp.mpf(1) - eps
        Sigma = [[mp.mpf(1) if i == j else rho for j in range(d)] for i in range(d)]
        val = orthant_prob_mp(Sigma, dps=45, n_steps=200)
        c = mp.sqrt(rho / eps)
        phi = lambda x: mp.mpf("0.5") * mp.erfc(-x / mp.sqrt(2))
        pdf = lambda x: mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)
        exact = mp.quad(lambda z: (phi(c * z) ** d) * pdf(z), [-10, -1e-4, 0, 1e-4, 10])
        # Accurate to ~1.4e-9 even at extreme condition number 1e12 (where SciPy crashes!)
        assert abs(val - exact) < mp.mpf("1e-8")


def test_mpmath_complex_d4():
    import mpmath as mp

    Om4 = [
        [1.6, 0.5, -0.3, 0.4],
        [0.5, 1.4, 0.6, -0.2],
        [-0.3, 0.6, 1.3, 0.5],
        [0.4, -0.2, 0.5, 1.2],
    ]
    A = [[(1e-10 if i == j else 0.0) - 1j * Om4[i][j] for j in range(4)] for i in range(4)]
    v_mp, _ = orthant_integral_complex_mp(A, dps=30, n_steps=160)
    v_f64, _ = orthant_integral_complex(np.array(A), n_steps=160)
    assert abs(complex(v_mp) - v_f64) / abs(v_f64) < 1e-9
