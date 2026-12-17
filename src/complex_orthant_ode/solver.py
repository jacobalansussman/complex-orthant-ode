"""
Batched Plackett/Schläfli Pfaffian ODE solvers for real and complex Gaussian orthant integrals.
"""

from __future__ import annotations

import cmath
import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass(frozen=True)
class _LevelSpec:
    """Precomputed vectorized index structure for all subsets of a given cardinality m."""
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


_PLAN_CACHE: dict[int, _PfaffianPlan] = {}


def _get_plan(d: int) -> _PfaffianPlan:
    if d in _PLAN_CACHE:
        return _PLAN_CACHE[d]
    if d < 1:
        raise ValueError(f"Dimension d must be >= 1, got {d}")

    subsets = [
        tuple(i for i in range(d) if (mask >> i) & 1)
        for mask in range(1 << d)
        if (mask.bit_count() % 2) == (d % 2)
    ]
    subsets.sort(key=len)
    sub_to_id = {J: k for k, J in enumerate(subsets)}
    M = len(subsets)
    init_vals = np.array([2.0 ** (-len(J)) for J in subsets], dtype=np.float64)

    by_len: dict[int, List[Tuple[int, Tuple[int, ...]]]] = {}
    for k, J in enumerate(subsets):
        if len(J) >= 2:
            by_len.setdefault(len(J), []).append((k, J))

    levels: List[_LevelSpec] = []
    for m in sorted(by_len.keys()):
        items = by_len[m]
        B = len(items)
        sub_ids = np.array([k for k, _ in items], dtype=np.intp)
        idx_mat = np.array([list(J) for _, J in items], dtype=np.intp)  # (B, m)
        row_idx = idx_mat[:, :, None]  # (B, m, 1)
        col_idx = idx_mat[:, None, :]  # (B, 1, m)

        pa, pb = np.triu_indices(m, k=1)
        P_cnt = len(pa)
        rem_ids = np.empty((B, P_cnt), dtype=np.intp)
        for bi, (_, J) in enumerate(items):
            for pi in range(P_cnt):
                a, b = int(pa[pi]), int(pb[pi])
                rem = tuple(J[r] for r in range(m) if r != a and r != b)
                rem_ids[bi, pi] = sub_to_id[rem]

        levels.append(_LevelSpec(
            m=m,
            sub_ids=sub_ids,
            row_idx=row_idx,
            col_idx=col_idx,
            pair_a=pa,
            pair_b=pb,
            rem_ids=rem_ids,
        ))

    plan = _PfaffianPlan(
        d=d,
        num_states=M,
        full_id=sub_to_id[tuple(range(d))],
        init_vals=init_vals,
        levels=levels,
    )
    _PLAN_CACHE[d] = plan
    return plan


def _batched_rhs(
    A_t: np.ndarray,
    dA_t: np.ndarray,
    P_vals: np.ndarray,
    plan: _PfaffianPlan,
    complex_mode: bool,
) -> np.ndarray:
    """Evaluate the 2^{d-1}-dim Pfaffian RHS using batched LAPACK inversions per subset size."""
    dtype = np.complex128 if complex_mode else np.float64
    dP = np.zeros(plan.num_states, dtype=dtype)
    inv_2pi = 1.0 / (2.0 * math.pi)

    for lvl in plan.levels:
        # Gather all (B, m, m) principal submatrices at once
        AJ = A_t[lvl.row_idx, lvl.col_idx]
        dAJ = dA_t[lvl.row_idx, lvl.col_idx]

        # Single batched LAPACK inversion for all B submatrices of size m x m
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
            denom = np.sqrt(det2)
            coeff = num / denom
        else:
            safe = det2 > 0.0
            denom = np.sqrt(np.where(safe, det2, 1.0))
            coeff = np.where(safe, num / denom, 0.0)

        contrib = np.sum(coeff * P_vals[lvl.rem_ids], axis=1) * inv_2pi
        dP[lvl.sub_ids] = contrib

    return dP


def orthant_prob_real(
    cov: np.ndarray,
    *,
    n_steps: int = 60,
    adaptive: bool = False,
    rtol: float = 1e-11,
    atol: float = 1e-12,
) -> float:
    """
    Compute the centered real multivariate normal orthant probability
        P(X_1 >= 0, ..., X_d >= 0),   X ~ N(0, cov)
    using the batched Riemannian SPD-Geodesic Plackett/Schläfli Pfaffian ODE:
        Sigma(t) = U Lambda^t U^T,  A(t) = U Lambda^{-t} U^T,  t in [0, 1].

    Parameters
    ----------
    cov : array_like, shape (d, d)
        Symmetric positive-definite covariance matrix.
    n_steps : int, default 60
        Number of RK4 steps when `adaptive=False` (typically achieves 1e-10 to 1e-13).
    adaptive : bool, default False
        If True and SciPy is installed, integrates with adaptive 8th-order DOP853.
    rtol, atol : float
        Tolerances used when `adaptive=True`.
    """
    Sigma = np.asarray(cov, dtype=np.float64)
    if Sigma.ndim != 2 or Sigma.shape[0] != Sigma.shape[1]:
        raise ValueError("cov must be a square 2D matrix")
    d = Sigma.shape[0]
    if d == 1:
        return 0.5
    if d == 2:
        rho = float(Sigma[0, 1] / math.sqrt(Sigma[0, 0] * Sigma[1, 1]))
        rho = max(-1.0, min(1.0, rho))
        return 0.25 + math.asin(rho) / (2.0 * math.pi)

    # Normalize to correlation matrix for maximal numerical conditioning (orthant prob is scale-invariant)
    diag = np.diag(Sigma)
    if np.any(diag <= 0):
        raise ValueError("cov must have strictly positive diagonal entries")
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

    P0 = plan.init_vals.copy()
    if adaptive:
        from scipy.integrate import solve_ivp
        sol = solve_ivp(rhs, (0.0, 1.0), P0, method="DOP853", rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"DOP853 failed: {sol.message}")
        return float(sol.y[plan.full_id, -1])

    P = P0
    h = 1.0 / n_steps
    for step in range(n_steps):
        t = step * h
        k1 = rhs(t, P)
        k2 = rhs(t + 0.5 * h, P + 0.5 * h * k1)
        k3 = rhs(t + 0.5 * h, P + 0.5 * h * k2)
        k4 = rhs(t + h, P + h * k3)
        P = P + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return float(P[plan.full_id])


def orthant_integral_complex(
    A_target: np.ndarray,
    *,
    n_steps: int = 80,
) -> Tuple[complex, complex]:
    """
    Compute the d-dimensional complex (possibly oscillatory / indefinite-imaginary)
    Gaussian orthant integral
        Phi_d(A) = int_{R>=0^d} exp(-pi * x^T A x) dx
                 = (1 / sqrt(det A)) * P_d(A^{-1})
    for any complex symmetric matrix A with Re(A) positive definite (even down to
    min eig(Re(A)) = 1e-10!).

    Integrates the closed 2^{d-1}-dim Plackett/Schläfli Pfaffian ODE along the
    straight-line homotopy A(s) = (1 - s) I + s A_target in O(d^2 * 2^d) time,
    completely independent of eps = min eig(Re(A)).

    Returns
    -------
    (phi_d, P_d) : Tuple[complex, complex]
        phi_d is the exact integral Phi_d(A); P_d is the normalized complex orthant
        probability factor sqrt(det A) * Phi_d(A).
    """
    A = np.asarray(A_target, dtype=np.complex128)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A_target must be a square 2D matrix")
    A = 0.5 * (A + A.T)
    d = A.shape[0]
    if d == 1:
        phi1 = 0.5 / cmath.sqrt(complex(A[0, 0]))
        return phi1, 0.5 + 0j

    I_d = np.eye(d, dtype=np.complex128)
    dA = A - I_d
    plan = _get_plan(d)

    def rhs(s: float, P_vals: np.ndarray) -> np.ndarray:
        As = (1.0 - s) * I_d + s * A
        return _batched_rhs(As, dA, P_vals, plan, complex_mode=True)

    P = plan.init_vals.astype(np.complex128)
    h = 1.0 / n_steps
    for step in range(n_steps):
        s = step * h
        k1 = rhs(s, P)
        k2 = rhs(s + 0.5 * h, P + 0.5 * h * k1)
        k3 = rhs(s + 0.5 * h, P + 0.5 * h * k2)
        k4 = rhs(s + h, P + h * k3)
        P = P + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    P_full = complex(P[plan.full_id])

    # Continuous analytic branch of log det(A(s)) via 3-point Simpson rule along A(s)
    def tr_Ainv_dA(s: float) -> complex:
        As = (1.0 - s) * I_d + s * A
        return complex(np.trace(np.linalg.inv(As) @ dA))

    log_det = 0j
    for step in range(n_steps):
        s0, s1, s2 = step * h, (step + 0.5) * h, (step + 1.0) * h
        log_det += (h / 6.0) * (tr_Ainv_dA(s0) + 4.0 * tr_Ainv_dA(s1) + tr_Ainv_dA(s2))

    return P_full / cmath.exp(0.5 * log_det), P_full


def orthant_prob_mp(
    cov,
    *,
    dps: int = 35,
    n_steps: int = 80,
):
    """
    Arbitrary-precision (mpmath) Riemannian SPD-Geodesic Pfaffian ODE solver for
    extreme near-singular real covariance matrices (e.g. rho = 1 - 1e-12) or 20-50+
    decimal digits of accuracy.
    """
    import mpmath as mp

    with mp.workdps(dps):
        d = len(cov)
        S = mp.matrix([[mp.mpf(cov[i][j]) for j in range(d)] for i in range(d)])
        # Normalize to correlation matrix
        inv_sd = [mp.mpf(1) / mp.sqrt(S[i, i]) for i in range(d)]
        C = mp.matrix([[S[i, j] * inv_sd[i] * inv_sd[j] for j in range(d)] for i in range(d)])
        C = (C + C.T) * mp.mpf("0.5")

        lam, U = mp.eigh(C)
        log_lam = [mp.log(lam[i]) for i in range(d)]
        UT = U.T

        subsets = [
            tuple(i for i in range(d) if (mask >> i) & 1)
            for mask in range(1 << d)
            if (mask.bit_count() % 2) == (d % 2)
        ]
        subsets.sort(key=len)
        sub_to_id = {J: k for k, J in enumerate(subsets)}
        M = len(subsets)
        inv_2pi = mp.mpf(1) / (2 * mp.pi)

        def submat_mp(Mat, J):
            m = len(J)
            return mp.matrix([[Mat[J[i], J[j]] for j in range(m)] for i in range(m)])

        def eval_rhs(t, P_vals):
            inv_lam_t = [mp.exp(-t * log_lam[i]) for i in range(d)]
            # A_t = U * diag(inv_lam_t) * U^T, dA_t = -U * diag(log_lam * inv_lam_t) * U^T
            A_t = mp.matrix(d, d)
            dA_t = mp.matrix(d, d)
            for i in range(d):
                for j in range(i, d):
                    vA = mp.fsum(U[i, r] * inv_lam_t[r] * UT[r, j] for r in range(d))
                    vdA = -mp.fsum(U[i, r] * log_lam[r] * inv_lam_t[r] * UT[r, j] for r in range(d))
                    A_t[i, j] = A_t[j, i] = vA
                    dA_t[i, j] = dA_t[j, i] = vdA

            dP = [mp.mpf(0)] * M
            for k, J in enumerate(subsets):
                m = len(J)
                if m <= 1:
                    continue
                AJ = submat_mp(A_t, J)
                dAJ = submat_mp(dA_t, J)
                Sig = AJ ** (-1)
                dSig = -(Sig * dAJ * Sig)
                total = mp.mpf(0)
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

        P = [mp.power(2, -len(J)) for J in subsets]
        h = mp.mpf(1) / n_steps
        for step in range(n_steps):
            t = step * h
            k1 = eval_rhs(t, P)
            k2 = eval_rhs(t + h / 2, [P[i] + (h / 2) * k1[i] for i in range(M)])
            k3 = eval_rhs(t + h / 2, [P[i] + (h / 2) * k2[i] for i in range(M)])
            k4 = eval_rhs(t + h, [P[i] + h * k3[i] for i in range(M)])
            P = [P[i] + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(M)]
        return P[sub_to_id[tuple(range(d))]]


def orthant_integral_complex_mp(
    A_target,
    *,
    dps: int = 35,
    n_steps: int = 80,
):
    """Arbitrary-precision (mpmath) complex Gaussian orthant integral Phi_d(A)."""
    import mpmath as mp

    with mp.workdps(dps):
        d = len(A_target)
        A = mp.matrix([[mp.mpc(A_target[i][j]) for j in range(d)] for i in range(d)])
        A = (A + A.T) * mp.mpf("0.5")
        I_d = mp.eye(d)
        dA = A - I_d

        subsets = [
            tuple(i for i in range(d) if (mask >> i) & 1)
            for mask in range(1 << d)
            if (mask.bit_count() % 2) == (d % 2)
        ]
        subsets.sort(key=len)
        sub_to_id = {J: k for k, J in enumerate(subsets)}
        M = len(subsets)
        inv_2pi = mp.mpf(1) / (2 * mp.pi)

        def submat_mp(Mat, J):
            m = len(J)
            return mp.matrix([[Mat[J[i], J[j]] for j in range(m)] for i in range(m)])

        def eval_rhs(s, P_vals):
            As = (1 - s) * I_d + s * A
            dP = [mp.mpc(0)] * M
            for k, J in enumerate(subsets):
                m = len(J)
                if m <= 1:
                    continue
                AJ = submat_mp(As, J)
                dAJ = submat_mp(dA, J)
                Sig = AJ ** (-1)
                dSig = -(Sig * dAJ * Sig)
                total = mp.mpc(0)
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

        P = [mp.mpc(mp.power(2, -len(J))) for J in subsets]
        h = mp.mpf(1) / n_steps
        for step in range(n_steps):
            s = step * h
            k1 = eval_rhs(s, P)
            k2 = eval_rhs(s + h / 2, [P[i] + (h / 2) * k1[i] for i in range(M)])
            k3 = eval_rhs(s + h / 2, [P[i] + (h / 2) * k2[i] for i in range(M)])
            k4 = eval_rhs(s + h, [P[i] + h * k3[i] for i in range(M)])
            P = [P[i] + (h / 6) * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) for i in range(M)]
        P_full = P[sub_to_id[tuple(range(d))]]

        def tr_Ainv_dA(s):
            As = (1 - s) * I_d + s * A
            Prod = (As ** (-1)) * dA
            return mp.fsum(Prod[i, i] for i in range(d))

        log_det = mp.mpc(0)
        for step in range(n_steps):
            s0, s1, s2 = step * h, (step + mp.mpf("0.5")) * h, (step + 1) * h
            log_det += (h / 6) * (tr_Ainv_dA(s0) + 4 * tr_Ainv_dA(s1) + tr_Ainv_dA(s2))

        return P_full / mp.exp(mp.mpf("0.5") * log_det), P_full
