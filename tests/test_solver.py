"""
Tests against references that do not share code with the solver:
closed forms (d = 1, 2, 3), exact 1D integrals for one-factor covariances,
mpmath quadrature for complex d = 2 (with the stationary point of the phase
resolved), Gauss-Legendre spherical quadrature for complex d = 3, 4, and
product/scaling identities.
"""
import cmath
import math

import mpmath as mp
import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.integrate import quad
from scipy.stats import norm

from complex_orthant_ode import (
    orthant_integral_complex,
    orthant_integral_complex_mp,
    orthant_prob_mp,
    orthant_prob_real,
)


def rel(a, b):
    return abs(a - b) / abs(b)


# --------------------------------------------------------------------------- #
# Independent references
# --------------------------------------------------------------------------- #

def exact_equicorr(d, rho):
    """P(X >= 0) for the equicorrelated model, as a 1D integral split at the step."""
    c = math.sqrt(rho / (1.0 - rho))
    f = lambda z: (norm.cdf(c * z) ** d) * norm.pdf(z)
    lo, _ = quad(f, -12.0, 0.0, epsabs=1e-15, epsrel=1e-14, limit=400)
    hi, _ = quad(f, 0.0, 12.0, epsabs=1e-15, epsrel=1e-14, limit=400)
    return lo + hi


def exact_equicorr_mp(d, rho, dps=30):
    with mp.workdps(dps):
        c = mp.sqrt(mp.mpf(rho) / (1 - mp.mpf(rho)))
        Phi = lambda x: mp.erfc(-x / mp.sqrt(2)) / 2
        pdf = lambda x: mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)
        pts = [-12, -1, -0.1, -0.01, -1e-3, -1e-4, 0, 1e-4, 1e-3, 0.01, 0.1, 1, 12]
        return float(mp.quad(lambda z: Phi(c * z) ** d * pdf(z), pts))


def exact_one_factor_mp(lam, dvec, dps=30):
    """P(X >= 0) for Sigma = diag(dvec) + lam lam^T:  int prod Phi(lam_i z / sqrt(d_i)) phi(z) dz."""
    with mp.workdps(dps):
        c = [mp.mpf(l) / mp.sqrt(mp.mpf(v)) for l, v in zip(lam, dvec)]
        Phi = lambda x: mp.erfc(-x / mp.sqrt(2)) / 2
        pdf = lambda x: mp.exp(-x * x / 2) / mp.sqrt(2 * mp.pi)
        f = lambda z: mp.fprod(Phi(ci * z) for ci in c) * pdf(z)
        pts = [-12, -1, -0.1, -0.01, -1e-3, 0, 1e-3, 0.01, 0.1, 1, 12]
        return float(mp.quad(f, pts))


def exact_d3(C):
    return 0.125 + (math.asin(C[0, 1]) + math.asin(C[0, 2]) + math.asin(C[1, 2])) / (4 * math.pi)


def phi2_quad(A, dps=40):
    """Phi_2(A) = (1/2pi) int_0^{pi/2} dtheta / q(theta), q = u^T A u, u = (cos, sin).

    Breakpoints are placed at the zeros of Im q in (0, pi/2), where the real part
    of 1/q is a Lorentzian of width ~ lambda_min(Re A); without them quadrature
    misses an O(1) contribution once that width is below ~1e-4.
    """
    A = np.asarray(A, dtype=complex)
    eps_hint = float(np.linalg.eigvalsh(A.real).min())
    with mp.workdps(dps):
        a, b, c = [mp.mpc(complex(x)) for x in (A[0, 0], A[0, 1], A[1, 1])]
        q = lambda th: a * mp.cos(th) ** 2 + 2 * b * mp.cos(th) * mp.sin(th) + c * mp.sin(th) ** 2
        W = A.imag
        pts = [mp.mpf(0), mp.pi / 8, mp.pi / 4, 3 * mp.pi / 8, mp.pi / 2]
        for t in np.roots([W[1, 1], 2 * W[0, 1], W[0, 0]]) if abs(W[1, 1]) > 1e-300 else []:
            if abs(t.imag) < 1e-12 and t.real > 0:
                th0 = math.atan(t.real)
                wp = abs(2 * (W[1, 1] - W[0, 0]) * math.sin(th0) * math.cos(th0) + 2 * W[0, 1] * math.cos(2 * th0))
                width = eps_hint / max(wp, 1e-300)
                pts += [mp.mpf(th0) + sgn * mp.mpf(width) * mp.mpf(10) ** k
                        for k in range(0, 7) for sgn in (-1, 1)] + [mp.mpf(th0)]
        pts = sorted(p for p in pts if 0 <= p <= mp.pi / 2)
        return complex(mp.quad(lambda th: 1 / q(th), pts, maxdegree=10) / (2 * mp.pi))


def phi_sphere(A, n):
    """Phi_d(A) = Gamma(d/2) / (2 pi^{d/2}) * int_{S^{d-1} cap orthant} (u^T A u)^{-d/2} dS, d in {3, 4}.

    Tensor Gauss-Legendre in hyperspherical angles.  The principal branch of
    q^{-d/2} is correct because Re q > 0.  Accurate (~1e-14) whenever the
    integrand is smooth, i.e. Im A definite or eps not small.
    """
    A = np.asarray(A, dtype=complex)
    d = A.shape[0]
    x, w = leggauss(n)
    th = (x + 1) * (math.pi / 4)
    wt = w * (math.pi / 4)
    if d == 3:
        T1, T2 = np.meshgrid(th, th, indexing="ij")
        U = np.stack([np.sin(T1) * np.cos(T2), np.sin(T1) * np.sin(T2), np.cos(T1)], -1)
        W = np.outer(wt, wt) * np.sin(T1)
    elif d == 4:
        T1, T2, T3 = np.meshgrid(th, th, th, indexing="ij")
        U = np.stack([np.cos(T1), np.sin(T1) * np.cos(T2),
                      np.sin(T1) * np.sin(T2) * np.cos(T3), np.sin(T1) * np.sin(T2) * np.sin(T3)], -1)
        W = wt[:, None, None] * wt[None, :, None] * wt[None, None, :] * np.sin(T1) ** 2 * np.sin(T2)
    else:
        raise ValueError("d must be 3 or 4")
    q = np.einsum("...i,ij,...j->...", U, A, U)
    return math.gamma(d / 2) / (2 * math.pi ** (d / 2)) * complex(np.sum(W * q ** (-d / 2)))


def random_spd(rng, d, shift=0.5):
    B = rng.normal(size=(d, d))
    return B @ B.T + shift * np.eye(d)


# --------------------------------------------------------------------------- #
# The references themselves (guards against a bad reference hiding solver error)
# --------------------------------------------------------------------------- #

def test_reference_equicorr_scipy_matches_mpmath_at_rho_0_9999():
    for d in (4, 6, 8):
        assert abs(exact_equicorr(d, 0.9999) - exact_equicorr_mp(d, 0.9999)) < 1e-13


def test_reference_phi2_quad_matches_closed_form_for_real_pd():
    rho = -0.35
    S = np.array([[1.0, rho], [rho, 1.0]])
    A = np.linalg.inv(S) / (2 * math.pi)
    ref = (0.25 + math.asin(rho) / (2 * math.pi)) / math.sqrt(np.linalg.det(A))
    assert rel(phi2_quad(A), ref) < 1e-13


# --------------------------------------------------------------------------- #
# Real orthant probabilities
# --------------------------------------------------------------------------- #

def test_real_d1_d2_closed_forms():
    assert orthant_prob_real([[3.0]]) == 0.5
    rho = 0.6
    Sigma2 = np.array([[4.0, 2.0 * 3.0 * rho], [2.0 * 3.0 * rho, 9.0]])
    assert abs(orthant_prob_real(Sigma2) - (0.25 + math.asin(rho) / (2.0 * math.pi))) < 1e-14


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("adaptive", [False, True])
def test_real_d3_closed_form(seed, adaptive):
    rng = np.random.default_rng(seed)
    S = random_spd(rng, 3, 0.3)
    Dn = np.diag(1 / np.sqrt(np.diag(S)))
    tol = 1e-10 if not adaptive else 1e-12
    assert abs(orthant_prob_real(S, adaptive=adaptive, n_steps=60) - exact_d3(Dn @ S @ Dn)) < tol


@pytest.mark.parametrize("d,rho,tol_rk4,tol_ad", [
    (3, 0.5, 1e-11, 1e-12),
    (4, 0.5, 1e-11, 1e-12),
    (4, 0.99, 1e-9, 1e-11),
    (4, 0.9999, 1e-8, 1e-10),
    (5, 0.5, 1e-10, 1e-12),
    (6, 0.5, 1e-10, 1e-12),
    (6, 0.99, 1e-8, 1e-10),
    (6, 0.9999, 1e-7, 1e-10),
    (8, 0.9999, 1e-7, 1e-10),
])
def test_real_equicorrelated_accuracy(d, rho, tol_rk4, tol_ad):
    Sigma = (1.0 - rho) * np.eye(d) + rho * np.ones((d, d))
    ref = exact_equicorr(d, rho)
    assert abs(orthant_prob_real(Sigma, adaptive=False, n_steps=60) - ref) < tol_rk4
    assert abs(orthant_prob_real(Sigma, adaptive=True) - ref) < tol_ad


@pytest.mark.parametrize("d", [5, 7, 9])
def test_real_one_factor_non_equicorrelated(d):
    rng = np.random.default_rng(100 + d)
    lam = rng.uniform(0.3, 2.0, size=d) * rng.choice([-1, 1], size=d)
    dvec = rng.uniform(0.05, 1.0, size=d)
    Sigma = np.diag(dvec) + np.outer(lam, lam)
    ref = exact_one_factor_mp(lam, dvec)
    assert abs(orthant_prob_real(Sigma, adaptive=False, n_steps=60) - ref) < 1e-9
    assert abs(orthant_prob_real(Sigma, adaptive=True) - ref) < 1e-11


def test_real_one_factor_ill_conditioned():
    rng = np.random.default_rng(7)
    d = 5
    lam = rng.uniform(0.5, 1.5, size=d)
    dvec = rng.uniform(0.5, 2.0, size=d) * 1e-6
    Sigma = np.diag(dvec) + np.outer(lam, lam)
    assert np.linalg.cond(Sigma) > 1e6
    ref = exact_one_factor_mp(lam, dvec)
    # Accuracy degrades with conditioning (round-off in the sub-covariance inversions):
    # ~1.5e-9 here for DOP853 at rtol=1e-11.
    assert abs(orthant_prob_real(Sigma, adaptive=True) - ref) < 1e-8
    assert abs(orthant_prob_real(Sigma, adaptive=False, n_steps=60) - ref) < 1e-5


def test_real_scale_invariance():
    rng = np.random.default_rng(7)
    Sigma = random_spd(rng, 5)
    scales = np.diag([0.1, 2.5, 10.0, 0.03, 7.0])
    v1 = orthant_prob_real(Sigma)
    v2 = orthant_prob_real(scales @ Sigma @ scales)
    assert abs(v1 - v2) < 1e-13


def test_real_default_uses_adaptive_when_scipy_present():
    rng = np.random.default_rng(3)
    Sigma = random_spd(rng, 6)
    assert orthant_prob_real(Sigma) == orthant_prob_real(Sigma, adaptive=True)


def test_real_rejects_bad_input():
    with pytest.raises(ValueError):
        orthant_prob_real(np.ones((2, 3)))
    with pytest.raises(ValueError):
        orthant_prob_real(np.array([[1.0, 2.0], [0.5, 1.0]]))          # not symmetric
    with pytest.raises(ValueError):
        orthant_prob_real(np.array([[1, .9, .9], [.9, 1, -.9], [.9, -.9, 1.0]]))  # not PD
    with pytest.raises(ValueError):
        orthant_prob_real(np.array([[1.0, 1.0], [1.0, 1.0]]))          # |rho| = 1
    with pytest.raises(ValueError):
        orthant_prob_real(np.array([[1.0, 0.0], [0.0, -1.0]]))         # negative diagonal
    with pytest.raises(ValueError):
        orthant_prob_real(np.array([[1.0, np.nan], [np.nan, 1.0]]))


# --------------------------------------------------------------------------- #
# Complex / oscillatory orthant integrals
# --------------------------------------------------------------------------- #

OM2_PD = np.array([[1.3, 0.7], [0.7, 0.9]])
OM2_INDEF = np.array([[1.3, 0.7], [0.7, -0.9]])
OM2_INDEF2 = np.array([[-2.0, 0.3], [0.3, 1.0]])


def test_complex_d1():
    phi, P = orthant_integral_complex([[0.3 - 2.0j]])
    assert rel(phi, 0.5 / cmath.sqrt(0.3 - 2.0j)) < 1e-15 and P == 0.5


@pytest.mark.parametrize("Om", [OM2_PD, OM2_INDEF, OM2_INDEF2], ids=["pd", "indef", "indef2"])
@pytest.mark.parametrize("eps", [1e-2, 1e-6, 1e-10])
@pytest.mark.parametrize("adaptive", [False, True])
def test_complex_d2_eps_sweep_vs_quadrature(Om, eps, adaptive):
    A = eps * np.eye(2) - 1j * Om
    ref = phi2_quad(A)
    phi, _ = orthant_integral_complex(A, adaptive=adaptive, n_steps=100)
    assert rel(phi, ref) < 1e-8


def test_complex_eps_independence_is_real_not_an_artifact():
    """The true integral converges as eps -> 0; the solver must track it, not freeze."""
    refs = [phi2_quad(eps * np.eye(2) - 1j * OM2_INDEF) for eps in (1e-2, 1e-6, 1e-10)]
    got = [orthant_integral_complex(eps * np.eye(2) - 1j * OM2_INDEF)[0] for eps in (1e-2, 1e-6, 1e-10)]
    assert abs(refs[0] - refs[2]) > 1e-5            # eps = 1e-2 is visibly different from the limit
    for r, g in zip(refs, got):
        assert rel(g, r) < 1e-9


@pytest.mark.parametrize("d,indefinite,eps,n", [
    (3, False, 0.3, 120), (3, False, 1e-3, 120), (3, False, 1e-10, 120),
    (3, True, 0.3, 400),      # indefinite: integrand is peaked, needs n >= 200
    (4, False, 0.3, 60), (4, False, 1e-10, 60),
])
def test_complex_d3_d4_vs_spherical_quadrature(d, indefinite, eps, n):
    rng = np.random.default_rng(d)
    B = rng.normal(size=(d, d))
    Om = (B + B.T) / 2 + 2.5 * np.eye(d)
    if indefinite:
        Om[d - 1, d - 1] = -1.5
        assert np.linalg.eigvalsh(Om).min() < 0
    A = eps * np.eye(d) - 1j * Om
    ref = phi_sphere(A, n)
    assert rel(phi_sphere(A, n // 2), ref) < 1e-11       # quadrature itself converged
    phi, _ = orthant_integral_complex(A)
    assert rel(phi, ref) < 1e-8


def test_complex_d4_block_diagonal_is_product_of_d2_indefinite_eps_1e_10():
    eps = 1e-10
    A4 = np.zeros((4, 4), complex)
    A4[:2, :2] = eps * np.eye(2) - 1j * OM2_INDEF
    A4[2:, 2:] = eps * np.eye(2) - 1j * OM2_INDEF2
    ref = phi2_quad(A4[:2, :2]) * phi2_quad(A4[2:, 2:])
    phi, _ = orthant_integral_complex(A4)
    assert rel(phi, ref) < 1e-8


@pytest.mark.parametrize("scale", [1.0, 1.0 / (2 * math.pi), 1e-3, 1e3])
def test_complex_reduces_to_real_for_spd_at_any_scale(scale):
    """Regression: without diagonal normalisation a badly scaled real A gave ~1e-3 error."""
    rng = np.random.default_rng(123)
    S = random_spd(rng, 5)
    A = np.linalg.inv(S) * scale
    P_real = orthant_prob_real(S, adaptive=True)
    ref_phi = P_real / math.sqrt(np.linalg.det(A))
    phi, Pn = orthant_integral_complex(A.astype(complex), adaptive=True)
    assert rel(phi, ref_phi) < 1e-9 and abs(phi.imag) < 1e-12 * abs(phi)
    assert rel(Pn.real, P_real) < 1e-9
    phi_rk4, _ = orthant_integral_complex(A.astype(complex), adaptive=False, n_steps=100)
    assert rel(phi_rk4, ref_phi) < 1e-6


def test_complex_real_diagonal_scaling_identity_and_P_norm_invariance():
    """Phi(D A D) = Phi(A) / det D for real positive diagonal D; sqrt(det A) Phi(A) is invariant."""
    Om = np.array([[1.2, 0.8, -0.5], [0.8, -0.7, 0.6], [-0.5, 0.6, 0.9]])
    assert np.linalg.eigvalsh(Om).min() < 0
    A = 1e-10 * np.eye(3) - 1j * Om
    phi0, P0 = orthant_integral_complex(A)
    for dg in ([0.5, 2.0, 1.3], [3.0, 0.2, 0.7], [0.1, 0.1, 0.1], [40.0, 1.0, 0.02]):
        D = np.diag(dg)
        phi, P = orthant_integral_complex(D @ A @ D)
        assert rel(phi * np.prod(dg), phi0) < 1e-10
        assert rel(P, P0) < 1e-10


def test_complex_rk4_and_adaptive_agree_dense_indefinite_d5():
    rng = np.random.default_rng(55)
    B = rng.normal(size=(5, 5))
    Om = (B + B.T) / 2
    Om -= np.trace(Om) / 5 * np.eye(5)                 # force indefiniteness
    assert np.linalg.eigvalsh(Om).min() < 0 < np.linalg.eigvalsh(Om).max()
    A = 1e-8 * np.eye(5) - 1j * Om
    phi_a, _ = orthant_integral_complex(A, adaptive=True)
    phi_a13, _ = orthant_integral_complex(A, adaptive=True, rtol=1e-13, atol=1e-15)
    assert rel(phi_a, phi_a13) < 1e-10                   # DOP853 converged
    e200 = rel(orthant_integral_complex(A, adaptive=False, n_steps=200)[0], phi_a13)
    e400 = rel(orthant_integral_complex(A, adaptive=False, n_steps=400)[0], phi_a13)
    assert e400 < 1e-8
    assert e200 / e400 > 8                               # RK4 converges to the DOP853 value at 4th order


def test_complex_rejects_bad_input():
    with pytest.raises(ValueError):
        orthant_integral_complex(np.array([[1.0, 0.3j], [0.0, 1.0]]))    # not symmetric
    with pytest.raises(ValueError):
        orthant_integral_complex(np.array([[1.0, 2.0], [2.0, 1.0]]) - 1j * np.eye(2))  # Re A indefinite
    with pytest.raises(ValueError):
        orthant_integral_complex(-1j * np.eye(2))                        # Re A = 0


# --------------------------------------------------------------------------- #
# mpmath backends
# --------------------------------------------------------------------------- #

def test_mpmath_extreme_conditioning():
    """d = 4, rho = 1 - 1e-12: float64 Genz/QMC cannot factor this covariance."""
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
        assert abs(val - exact) < mp.mpf("1e-8")


def test_mpmath_real_matches_float64_and_converges_at_4th_order():
    rng = np.random.default_rng(9)
    S = random_spd(rng, 4)
    ref = orthant_prob_real(S, adaptive=True, rtol=1e-13, atol=1e-15)
    e40 = abs(float(orthant_prob_mp(S.tolist(), dps=25, n_steps=40)) - ref)
    e80 = abs(float(orthant_prob_mp(S.tolist(), dps=25, n_steps=80)) - ref)
    assert e80 < 1e-10
    assert e40 / e80 > 8      # the mp backend is fixed-step RK4: error ~ n_steps^-4


def test_mpmath_complex_d2_vs_quadrature_indefinite_eps_1e_10():
    A = 1e-10 * np.eye(2) - 1j * OM2_INDEF
    v_mp, _ = orthant_integral_complex_mp(A, dps=25, n_steps=80)
    assert rel(complex(v_mp), phi2_quad(A)) < 1e-8


def test_mpmath_complex_d4_matches_float64():
    Om4 = [[1.6, 0.5, -0.3, 0.4], [0.5, 1.4, 0.6, -0.2], [-0.3, 0.6, 1.3, 0.5], [0.4, -0.2, 0.5, 1.2]]
    A = [[(1e-10 if i == j else 0.0) - 1j * Om4[i][j] for j in range(4)] for i in range(4)]
    v_mp, P_mp = orthant_integral_complex_mp(A, dps=30, n_steps=160)
    # Same discretisation in float64 must agree to round-off ...
    v_rk4, P_rk4 = orthant_integral_complex(np.array(A), adaptive=False, n_steps=160)
    assert rel(complex(v_mp), v_rk4) < 1e-11
    assert rel(complex(P_mp), P_rk4) < 1e-11
    # ... and both carry the RK4-160 truncation error (~1.4e-8 here) relative to DOP853.
    v_ad, P_ad = orthant_integral_complex(np.array(A), adaptive=True)
    assert rel(complex(v_mp), v_ad) < 1e-7
    assert rel(complex(P_mp), P_ad) < 1e-7
