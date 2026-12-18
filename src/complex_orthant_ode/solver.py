"""
Holonomic-gradient (Plackett) Pfaffian ODE solvers for real and complex Gaussian
orthant integrals.

Method
------
For ``X ~ N(0, Sigma)`` the centered orthant probability ``P_d(Sigma) = P(X >= 0)``
satisfies Plackett's (1954) reduction formula.  Koyama & Takemura (2015) showed
that the holonomic gradient method applied to orthant probabilities is a
numerically stable variant of that formula: the vector of orthant probabilities
of all principal sub-covariances with ``|J| = d, d-2, d-4, ...`` satisfies a
closed linear ODE (a Pfaffian system of rank ``2^(d-1)``) along any path
``Sigma(t)`` in the space of covariance matrices.  Integrating from
``Sigma(0) = I`` (where every ``P_J = 2^-|J|``) to the target gives ``P_d``.

This module implements that system with a vectorised NumPy right-hand side
(one batched LAPACK inversion per subset size) and extends it to complex
symmetric matrices ``A`` with positive-definite real part, i.e. to the
Fresnel-type integrals ``Phi_d(A) = int_{x >= 0} exp(-pi x^T A x) dx``.
The extension is legitimate because the Pfaffian coefficients are analytic in
``A`` on the set of such matrices, and the only square root in them,
``sqrt(det Sigma_ab)`` for a 2x2 principal submatrix of ``Sigma = A^-1``, never
meets its branch cut there: a matrix with positive-definite real part has all
eigenvalues in the open right half-plane, as does its inverse and every
principal submatrix of it, so the determinant of a 2x2 one has argument in
``(-pi, pi)``.

References
----------
R. L. Plackett, "A reduction formula for normal multivariate integrals",
    Biometrika 41 (1954) 351-360.
T. Koyama, A. Takemura, "Calculation of orthant probabilities by the holonomic
    gradient method", Japan J. Indust. Appl. Math. 32 (2015) 187-204,
    arXiv:1211.6822.  Reference implementation: R package ``hgm``, function
    ``hgm.ncorthant`` (which also handles non-centered orthants).
T. Miwa, A. J. Hayter, S. Kuriki, "The evaluation of general non-centred orthant
    probabilities", J. R. Statist. Soc. B 65 (2003) 223-234 (R: ``mvtnorm``,
    ``algorithm = Miwa()``).
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------------------- #
# Subset bookkeeping
# --------------------------------------------------------------------------- #

def _parity_subsets(d: int) -> List[Tuple[int, ...]]:
    """All subsets J of {0..d-1} with |J| == d (mod 2), sorted by size.

    These are exactly the states coupled to the full set by Plackett's
    recursion (each step removes a pair of indices).  ``bin(mask).count`` is
    used instead of ``int.bit_count`` so that Python 3.9 is supported.
    """
    subsets = [
        tuple(i for i in range(d) if (mask >> i) & 1)
        for mask in range(1 << d)
        if bin(mask).count("1") % 2 == d % 2
    ]
    subsets.sort(key=len)
    return subsets


@dataclass(frozen=True)
class _LevelSpec:
    """Precomputed vectorised index structure for all subsets of one cardinality m."""
    m: int
    sub_ids: np.ndarray        # shape (B,)
    row_idx: np.ndarray        # shape (B, m, 1)
    col_idx: np.ndarray        # shape (B, 1, m)
    pair_a: np.ndarray         # shape (P,)
    pair_b: np.ndarray         # shape (P,)
    rem_ids: np.ndarray        # shape (B, P)


@dataclass(frozen=True)
class _PfaffianPlan:
    d: int
    num_states: int
    full_id: int
    init_vals: np.ndarray      # shape (M,)
    levels: List[_LevelSpec]


_PLAN_CACHE: "dict[int, _PfaffianPlan]" = {}


def _get_plan(d: int) -> _PfaffianPlan:
    if d in _PLAN_CACHE:
        return _PLAN_CACHE[d]
    if d < 1:
        raise ValueError(f"Dimension d must be >= 1, got {d}")

    subsets = _parity_subsets(d)
    sub_to_id = {J: k for k, J in enumerate(subsets)}
    M = len(subsets)
    init_vals = np.array([2.0 ** (-len(J)) for J in subsets], dtype=np.float64)

    by_len: "dict[int, List[Tuple[int, Tuple[int, ...]]]]" = {}
    for k, J in enumerate(subsets):
        if len(J) >= 2:
            by_len.setdefault(len(J), []).append((k, J))

    levels: List[_LevelSpec] = []
    for m in sorted(by_len.keys()):
        items = by_len[m]
        B = len(items)
        sub_ids = np.array([k for k, _ in items], dtype=np.intp)
        idx_mat = np.array([list(J) for _, J in items], dtype=np.intp)  # (B, m)
        row_idx = idx_mat[:, :, None]
        col_idx = idx_mat[:, None, :]

        pa, pb = np.triu_indices(m, k=1)
        P_cnt = len(pa)
        rem_ids = np.empty((B, P_cnt), dtype=np.intp)
        for bi, (_, J) in enumerate(items):
            for pi in range(P_cnt):
                a, b = int(pa[pi]), int(pb[pi])
                rem = tuple(J[r] for r in range(m) if r != a and r != b)
                rem_ids[bi, pi] = sub_to_id[rem]

        levels.append(_LevelSpec(m=m, sub_ids=sub_ids, row_idx=row_idx, col_idx=col_idx,
                                 pair_a=pa, pair_b=pb, rem_ids=rem_ids))

    plan = _PfaffianPlan(d=d, num_states=M, full_id=sub_to_id[tuple(range(d))],
                         init_vals=init_vals, levels=levels)
    _PLAN_CACHE[d] = plan
    return plan


# --------------------------------------------------------------------------- #
# Right-hand side and time stepping
# --------------------------------------------------------------------------- #

def _batched_rhs(
    A_t: np.ndarray,
    dA_t: np.ndarray,
    P_vals: np.ndarray,
    plan: _PfaffianPlan,
    complex_mode: bool,
) -> np.ndarray:
    """Evaluate the rank-2^(d-1) Pfaffian right-hand side.

    For each subset J with |J| >= 2 (all of one size handled in a single batched
    LAPACK call):

        dP_J/dt = (1/2pi) * sum_{a<b in J} c_ab(t) * P_{J \\ {a,b}},

        c_ab = (dSig_ab - sig_ab/2 * (dSig_aa/sig_aa + dSig_bb/sig_bb))
               / sqrt(sig_aa sig_bb - sig_ab^2),

    where ``Sig = (A_J)^-1`` is the covariance of the marginal on J.  In complex
    mode the principal square root is the correct analytic branch (see module
    docstring).
    """
    dtype = np.complex128 if complex_mode else np.float64
    dP = np.zeros(plan.num_states, dtype=dtype)
    inv_2pi = 1.0 / (2.0 * math.pi)

    for lvl in plan.levels:
        AJ = A_t[lvl.row_idx, lvl.col_idx]
        dAJ = dA_t[lvl.row_idx, lvl.col_idx]

        Sig = np.linalg.inv(AJ)
        dSig = -(Sig @ dAJ @ Sig)

        pa, pb = lvl.pair_a, lvl.pair_b
        saa = Sig[:, pa, pa]
        sbb = Sig[:, pb, pb]
        sab = Sig[:, pa, pb]
        dsaa = dSig[:, pa, pa]
        dsbb = dSig[:, pb, pb]
        dsab = dSig[:, pa, pb]

        det2 = saa * sbb - sab * sab
        num = dsab - 0.5 * sab * (dsaa / saa + dsbb / sbb)
        if complex_mode:
            coeff = num / np.sqrt(det2)
        else:
            # det2 > 0 exactly for SPD input; the guard only absorbs round-off
            # in pathologically conditioned cases.
            safe = det2 > 0.0
            denom = np.sqrt(np.where(safe, det2, 1.0))
            coeff = np.where(safe, num / denom, 0.0)

        dP[lvl.sub_ids] = np.sum(coeff * P_vals[lvl.rem_ids], axis=1) * inv_2pi

    return dP


_SCIPY_AVAILABLE: Optional[bool] = None


def _have_scipy() -> bool:
    global _SCIPY_AVAILABLE
    if _SCIPY_AVAILABLE is None:
        try:
            import scipy.integrate  # noqa: F401
            _SCIPY_AVAILABLE = True
        except ImportError:
            _SCIPY_AVAILABLE = False
    return _SCIPY_AVAILABLE


def _resolve_adaptive(adaptive: Optional[bool]) -> bool:
    if adaptive is None:
        return _have_scipy()
    if adaptive and not _have_scipy():
        raise ImportError("adaptive=True requires SciPy (pip install 'complex-orthant-ode[scipy]')")
    return bool(adaptive)


def _integrate(
    rhs: Callable[[float, np.ndarray], np.ndarray],
    P0: np.ndarray,
    *,
    adaptive: Optional[bool],
    n_steps: int,
    rtol: float,
    atol: float,
) -> np.ndarray:
    """Integrate dP/dt = rhs(t, P) from t=0 to t=1."""
    if _resolve_adaptive(adaptive):
        from scipy.integrate import solve_ivp
        sol = solve_ivp(rhs, (0.0, 1.0), P0, method="DOP853", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"DOP853 failed: {sol.message}")
        return sol.y[:, -1]

    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    P = P0.copy()
    h = 1.0 / n_steps
    for step in range(n_steps):
        t = step * h
        k1 = rhs(t, P)
        k2 = rhs(t + 0.5 * h, P + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, P + 0.5 * h * k2)
        k4 = rhs(t + h, P + h * k3)
        P = P + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return P


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #

def _as_symmetric_square(M, name: str, dtype) -> np.ndarray:
    M = np.asarray(M, dtype=dtype)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError(f"{name} must be a square 2D matrix, got shape {M.shape}")
    if M.shape[0] == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(M)):
        raise ValueError(f"{name} contains non-finite entries")
    scale = max(float(np.max(np.abs(M))), np.finfo(np.float64).tiny)
    asym = float(np.max(np.abs(M - M.T)))
    if asym > 1e-10 * scale:
        raise ValueError(f"{name} must be symmetric (max |M - M^T| = {asym:.3e}, max |M| = {scale:.3e})")
    return 0.5 * (M + M.T)


# --------------------------------------------------------------------------- #
# Real orthant probability
# --------------------------------------------------------------------------- #

def orthant_prob_real(
    cov,
    *,
    adaptive: Optional[bool] = None,
    n_steps: int = 60,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> float:
    """
    Centered real multivariate normal orthant probability
        P(X_1 >= 0, ..., X_d >= 0),   X ~ N(0, cov).

    The Pfaffian system is integrated along the SPD geodesic from the identity
    to the correlation matrix, ``Sigma(t) = U Lambda^t U^T``, which spreads the
    conditioning of the problem evenly over ``t in [0, 1]``.

    Parameters
    ----------
    cov : array_like, shape (d, d)
        Symmetric positive-definite covariance matrix.  Only the correlation
        matrix matters (the orthant probability is scale invariant).
    adaptive : bool or None, default None
        ``True``: adaptive 8th-order DOP853 (needs SciPy); ``False``: fixed-step
        classical RK4 with ``n_steps`` steps; ``None``: DOP853 if SciPy is
        importable, else RK4.
    n_steps : int, default 60
        RK4 step count when the fixed-step integrator is used.  60 steps give
        roughly 1e-11 absolute accuracy for well-conditioned matrices and
        ~1e-8 at condition numbers around 1e9; DOP853 is typically both faster
        and 100x more accurate.
    rtol, atol : float
        DOP853 tolerances.

    Returns
    -------
    float
    """
    Sigma = _as_symmetric_square(cov, "cov", np.float64)
    d = Sigma.shape[0]
    diag = np.diag(Sigma)
    if np.any(diag <= 0):
        raise ValueError("cov must have strictly positive diagonal entries")
    if d == 1:
        return 0.5
    if d == 2:
        rho = float(Sigma[0, 1] / math.sqrt(Sigma[0, 0] * Sigma[1, 1]))
        if abs(rho) >= 1.0:
            raise ValueError("cov is not positive definite (|rho| >= 1)")
        return 0.25 + math.asin(rho) / (2.0 * math.pi)

    inv_sd = 1.0 / np.sqrt(diag)
    Corr = (Sigma * inv_sd[:, None]) * inv_sd[None, :]
    Corr = 0.5 * (Corr + Corr.T)

    lam, U = np.linalg.eigh(Corr)
    if np.any(lam <= 0):
        raise ValueError(f"cov is not positive definite (min eigenvalue = {lam.min():.3e})")
    log_lam = np.log(lam)
    plan = _get_plan(d)

    def rhs(t: float, P_vals: np.ndarray) -> np.ndarray:
        inv_lam_t = np.exp(-t * log_lam)
        A_t = (U * inv_lam_t) @ U.T
        dA_t = -(U * (log_lam * inv_lam_t)) @ U.T
        return _batched_rhs(A_t, dA_t, P_vals, plan, complex_mode=False)

    P = _integrate(rhs, plan.init_vals, adaptive=adaptive, n_steps=n_steps, rtol=rtol, atol=atol)
    return float(P[plan.full_id].real)


# --------------------------------------------------------------------------- #
# Complex (Fresnel / oscillatory) orthant integral
# --------------------------------------------------------------------------- #

def _logdet_continuous(A: np.ndarray) -> complex:
    """log det A on the branch continuous along ``(1-s) I + s A``, ``s in [0, 1]``.

    For a matrix with positive-definite real part every eigenvalue lies in the
    open right half-plane, so ``sum(Log lambda_k)`` with principal logarithms is
    continuous along the homotopy and vanishes at ``A = I``.  The modulus is
    taken from an LU factorisation; the eigenvalues only fix the integer
    winding number of the phase.
    """
    sign, logabs = np.linalg.slogdet(A)
    phase_principal = float(np.angle(sign))
    phase_cont = float(np.sum(np.angle(np.linalg.eigvals(A))))
    k = round((phase_cont - phase_principal) / (2.0 * math.pi))
    return complex(logabs, phase_principal + 2.0 * math.pi * k)


def orthant_integral_complex(
    A_target,
    *,
    adaptive: Optional[bool] = None,
    n_steps: int = 80,
    rtol: float = 1e-11,
    atol: float = 1e-13,
) -> Tuple[complex, complex]:
    """
    d-dimensional complex (possibly oscillatory / indefinite-imaginary) Gaussian
    orthant integral
        Phi_d(A) = int_{R>=0^d} exp(-pi x^T A x) dx  =  P_d(A) / sqrt(det A)
    for complex symmetric ``A`` with positive-definite real part.

    The input is first rescaled by a real diagonal congruence to unit-modulus
    diagonal (``Phi(A) = det(D) Phi(D A D)`` for real positive diagonal ``D``),
    which removes the dependence of the step-size error on the overall scale of
    ``A``.  The Pfaffian system is then integrated along the straight line from
    ``I`` to the rescaled matrix, and ``sqrt(det A)`` is evaluated on the branch
    continuous along that line.

    The cost is ``O(d^2 2^d)`` per right-hand-side evaluation and does not
    depend on ``eps = lambda_min(Re A)``: ``eps = 1e-10`` costs the same as
    ``eps = 1`` and is verified against independent quadrature in the test
    suite.  (Quadrature-based methods degrade as ``eps -> 0`` when ``Im A`` is
    indefinite because the integrand then has a stationary surface.)

    Parameters
    ----------
    A_target : array_like, shape (d, d)
        Complex symmetric matrix with positive-definite real part.
    adaptive, n_steps, rtol, atol
        As in :func:`orthant_prob_real`.

    Returns
    -------
    (phi_d, P_d) : tuple of complex
        ``phi_d = Phi_d(A)`` and the normalised factor ``P_d = sqrt(det A) Phi_d(A)``
        (which equals the real orthant probability of ``A^-1`` when ``A`` is real).
    """
    A = _as_symmetric_square(A_target, "A_target", np.complex128)
    d = A.shape[0]

    re_eigs = np.linalg.eigvalsh(A.real)
    if re_eigs.min() <= 0:
        raise ValueError(f"Re(A_target) must be positive definite (min eigenvalue = {re_eigs.min():.3e})")

    if d == 1:
        return 0.5 / cmath.sqrt(complex(A[0, 0])), 0.5 + 0j

    scale = 1.0 / np.sqrt(np.abs(np.diag(A)))          # real, positive
    An = A * scale[:, None] * scale[None, :]            # unit-modulus diagonal
    I_d = np.eye(d, dtype=np.complex128)
    dA = An - I_d
    plan = _get_plan(d)

    def rhs(s: float, P_vals: np.ndarray) -> np.ndarray:
        As = (1.0 - s) * I_d + s * An
        return _batched_rhs(As, dA, P_vals, plan, complex_mode=True)

    P0 = plan.init_vals.astype(np.complex128)
    P = _integrate(rhs, P0, adaptive=adaptive, n_steps=n_steps, rtol=rtol, atol=atol)
    P_full = complex(P[plan.full_id])

    log_det_n = _logdet_continuous(An)
    phi_n = P_full * cmath.exp(-0.5 * log_det_n)
    return phi_n * float(np.prod(scale)), P_full


# --------------------------------------------------------------------------- #
# Arbitrary-precision (mpmath) backends
# --------------------------------------------------------------------------- #

def _mp_pfaffian_rhs(mp, As, dAs, P_vals, subsets, sub_to_id, zero):
    """Scalar-loop mpmath version of :func:`_batched_rhs`."""
    inv_2pi = mp.mpf(1) / (2 * mp.pi)
    M = len(subsets)
    dP = [zero] * M

    def submat(Mat, J):
        m = len(J)
        return mp.matrix([[Mat[J[i], J[j]] for j in range(m)] for i in range(m)])

    for k, J in enumerate(subsets):
        m = len(J)
        if m <= 1:
            continue
        Sig = submat(As, J) ** (-1)
        dSig = -(Sig * submat(dAs, J) * Sig)
        total = zero
        for a in range(m):
            saa, dsaa = Sig[a, a], dSig[a, a]
            for b in range(a + 1, m):
                sbb, dsbb = Sig[b, b], dSig[b, b]
                sab, dsab = Sig[a, b], dSig[a, b]
                denom = mp.sqrt(saa * sbb - sab * sab)
                num = dsab - mp.mpf("0.5") * sab * (dsaa / saa + dsbb / sbb)
                rem = tuple(J[r] for r in range(m) if r != a and r != b)
                total += (num / denom) * P_vals[sub_to_id[rem]]
        dP[k] = total * inv_2pi
    return dP


def _mp_rk4(mp, eval_rhs, P, n_steps):
    M = len(P)
    h = mp.mpf(1) / n_steps
    for step in range(n_steps):
        t = step * h
        k1 = eval_rhs(t, P)
        k2 = eval_rhs(t + h / 2, [P[i] + (h / 2) * k1[i] for i in range(M)])
        k3 = eval_rhs(t + h / 2, [P[i] + (h / 2) * k2[i] for i in range(M)])
        k4 = eval_rhs(t + h, [P[i] + h * k3[i] for i in range(M)])
        P = [P[i] + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(M)]
    return P


def orthant_prob_mp(cov, *, dps: int = 35, n_steps: int = 80):
    """
    Arbitrary-precision (mpmath) version of :func:`orthant_prob_real` for
    extremely ill-conditioned covariances (e.g. ``rho = 1 - 1e-12``) or for
    more than double-precision accuracy.  Fixed-step RK4 with ``n_steps`` steps
    along the SPD geodesic; the result is an ``mpmath.mpf``.
    """
    import mpmath as mp

    with mp.workdps(dps):
        d = len(cov)
        S = mp.matrix([[mp.mpf(cov[i][j]) for j in range(d)] for i in range(d)])
        inv_sd = [mp.mpf(1) / mp.sqrt(S[i, i]) for i in range(d)]
        C = mp.matrix([[S[i, j] * inv_sd[i] * inv_sd[j] for j in range(d)] for i in range(d)])
        C = (C + C.T) * mp.mpf("0.5")

        lam, U = mp.eigh(C)
        if min(lam) <= 0:
            raise ValueError("cov is not positive definite")
        log_lam = [mp.log(lam[i]) for i in range(d)]
        UT = U.T

        subsets = _parity_subsets(d)
        sub_to_id = {J: k for k, J in enumerate(subsets)}

        def eval_rhs(t, P_vals):
            inv_lam_t = [mp.exp(-t * log_lam[i]) for i in range(d)]
            A_t = mp.matrix(d, d)
            dA_t = mp.matrix(d, d)
            for i in range(d):
                for j in range(i, d):
                    vA = mp.fsum(U[i, r] * inv_lam_t[r] * UT[r, j] for r in range(d))
                    vdA = -mp.fsum(U[i, r] * log_lam[r] * inv_lam_t[r] * UT[r, j] for r in range(d))
                    A_t[i, j] = A_t[j, i] = vA
                    dA_t[i, j] = dA_t[j, i] = vdA
            return _mp_pfaffian_rhs(mp, A_t, dA_t, P_vals, subsets, sub_to_id, mp.mpf(0))

        P = [mp.power(2, -len(J)) for J in subsets]
        P = _mp_rk4(mp, eval_rhs, P, n_steps)
        return P[sub_to_id[tuple(range(d))]]


def orthant_integral_complex_mp(A_target, *, dps: int = 35, n_steps: int = 80):
    """
    Arbitrary-precision (mpmath) version of :func:`orthant_integral_complex`.
    Returns ``(Phi_d(A), sqrt(det A) Phi_d(A))`` as ``mpmath.mpc``.
    """
    import mpmath as mp

    with mp.workdps(dps):
        d = len(A_target)
        A = mp.matrix([[mp.mpc(A_target[i][j]) for j in range(d)] for i in range(d)])
        A = (A + A.T) * mp.mpf("0.5")

        # Same real diagonal rescaling as the float64 solver.
        scale = [mp.mpf(1) / mp.sqrt(abs(A[i, i])) for i in range(d)]
        An = mp.matrix([[A[i, j] * scale[i] * scale[j] for j in range(d)] for i in range(d)])
        I_d = mp.eye(d)
        dA = An - I_d

        subsets = _parity_subsets(d)
        sub_to_id = {J: k for k, J in enumerate(subsets)}

        def eval_rhs(s, P_vals):
            As = (1 - s) * I_d + s * An
            return _mp_pfaffian_rhs(mp, As, dA, P_vals, subsets, sub_to_id, mp.mpc(0))

        P = [mp.mpc(mp.power(2, -len(J))) for J in subsets]
        P = _mp_rk4(mp, eval_rhs, P, n_steps)
        P_full = P[sub_to_id[tuple(range(d))]]

        # Continuous branch of log det: eigenvalues lie in the right half-plane.
        eigs = mp.eig(An, left=False, right=False)
        log_det_n = mp.fsum(mp.log(eigs[k]) for k in range(d))
        phi_n = P_full / mp.exp(mp.mpf("0.5") * log_det_n)
        det_scale = mp.fprod(scale)
        return phi_n * det_scale, P_full
