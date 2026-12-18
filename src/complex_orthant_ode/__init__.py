"""
complex_orthant_ode
===================

Holonomic-gradient (Plackett) Pfaffian ODE solvers for

1. real centered multivariate normal orthant probabilities
       P(X_1 >= 0, ..., X_d >= 0),  X ~ N(0, Sigma),
2. complex / oscillatory Gaussian orthant integrals
       Phi_d(A) = int_{R>=0^d} exp(-pi x^T A x) dx,  Re(A) positive definite,
3. arbitrary-precision (mpmath) versions of both.

The state vector has 2^(d-1) components, so the solvers are intended for
d <= ~12.  Only the centered orthant is supported.  See ``solver`` for the
method and references (Plackett 1954; Koyama & Takemura 2015).
"""

from .solver import (
    orthant_integral_complex,
    orthant_integral_complex_mp,
    orthant_prob_mp,
    orthant_prob_real,
)

__all__ = [
    "orthant_prob_real",
    "orthant_integral_complex",
    "orthant_prob_mp",
    "orthant_integral_complex_mp",
]
__version__ = "0.2.0"
