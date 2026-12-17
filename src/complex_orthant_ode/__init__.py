"""
complex_orthant_ode
===================

Deterministic Plackett/Schläfli Pfaffian ODE solver for:
1. Real multivariate normal orthant probabilities P(X_1 >= 0, ..., X_d >= 0) via
   a batched 3D-NumPy Riemannian SPD-Geodesic ODE (Sigma(t) = U Lambda^t U^T),
   delivering 10^-11 to 10^-13 accuracy for moderate d (d <= 12).
2. Complex / oscillatory / indefinite Fresnel Gaussian orthant integrals
       Phi_d(A) = int_{R>=0^d} exp(-pi * x^T A x) dx
   for Re(A) > 0 down to eps = 10^-10, completely immune to the numerical sign problem
   and with runtime O(d^2 * 2^d * poly(P)) independent of eps.
3. Optional arbitrary-precision mpmath backend for extreme conditioning (e.g. rho = 1 - 1e-12)
   or 25+ decimal digits of precision.
"""

from .solver import (
    orthant_prob_real,
    orthant_integral_complex,
    orthant_prob_mp,
    orthant_integral_complex_mp,
)

__all__ = [
    "orthant_prob_real",
    "orthant_integral_complex",
    "orthant_prob_mp",
    "orthant_integral_complex_mp",
]
__version__ = "0.1.0"
