"""Moebius, Walsh-Hadamard and interaction-index transforms of value tensors.

All transforms run in ``O(n 2**n)`` operations (``O(n**2 2**n)`` for the Shapley interaction index)
and keep integer dtypes where the transform has integer coefficients.
"""
from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import comb

import numpy as np

from ._tensor import apply_local, as_tensor

__all__ = ["dividends", "values_from_dividends", "walsh", "fourier_coefficients", "banzhaf_interaction",
           "shapley_interaction", "dividends_from_shapley_interaction", "superset_transform",
           "bernoulli_numbers", "mean_zero", "Z", "Z_INV", "HADAMARD"]

Z = np.array([[1, 0], [1, 1]])
Z_INV = np.array([[1, 0], [-1, 1]])
HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]]) / np.sqrt(2.0)


def dividends(V) -> np.ndarray:
    """Harsanyi dividends ``d_T = sum_{U <= T} (-1)^{|T|-|U|} v(U)`` (Moebius transform)."""
    return apply_local(as_tensor(V), Z_INV)


def values_from_dividends(D) -> np.ndarray:
    """Inverse Moebius transform ``v(S) = sum_{T <= S} d_T``."""
    return apply_local(as_tensor(D), Z)


def mean_zero(V) -> np.ndarray:
    V = as_tensor(V, float)
    return V - V.mean()


def walsh(V) -> np.ndarray:
    """Orthonormal Walsh-Hadamard transform ``F = (H x ... x H) V``; it preserves singular values of
    every unfolding."""
    return apply_local(as_tensor(V, float), HADAMARD)


def fourier_coefficients(V) -> np.ndarray:
    """Fourier-Walsh coefficients ``v_hat(S) = 2^-n sum_X (-1)^{|S & X|} v(X)``."""
    V = as_tensor(V, float)
    return walsh(V) * 2.0 ** (-V.ndim / 2)


def banzhaf_interaction(V) -> np.ndarray:
    """Banzhaf interaction index ``I_B(T) = sum_{U >= T} 2^{-(|U|-|T|)} d_U``."""
    K = np.array([[1.0, 0.5], [0.0, 1.0]])
    return apply_local(dividends(as_tensor(V, float)), K)


def superset_transform(X, weights) -> np.ndarray:
    """``out(T) = sum_{U >= T} w[|U \\ T|] X(U)`` for a weight sequence ``w`` of length at least ``n+1``."""
    X = as_tensor(X, float)
    n = X.ndim
    w = np.asarray(weights, dtype=float)
    if w.size < n + 1:
        raise ValueError(f"need {n + 1} weights, got {w.size}")
    A = np.zeros(X.shape + (n + 1,))
    A[..., 0] = X
    for ax in range(n):
        A0 = np.take(A, 0, axis=ax)
        A1 = np.take(A, 1, axis=ax)
        new0 = A0.copy()
        new0[..., 1:] += A1[..., :-1]
        A = np.stack([new0, A1], axis=ax)
    return A @ w[:n + 1]


def shapley_interaction(V) -> np.ndarray:
    """Shapley interaction index (Grabisch and Roubens), ``I(T) = sum_{U >= T} d_U / (|U|-|T|+1)``."""
    D = dividends(as_tensor(V, float))
    n = D.ndim
    return superset_transform(D, 1.0 / np.arange(1, n + 2))


@lru_cache(maxsize=None)
def _bernoulli(m: int) -> tuple:
    B = [Fraction(1)]
    for k in range(1, m + 1):
        B.append(-sum(Fraction(comb(k + 1, j)) * B[j] for j in range(k)) / (k + 1))
    return tuple(B)


def bernoulli_numbers(m: int, exact: bool = False):
    """Bernoulli numbers ``B_0, ..., B_m`` with ``B_1 = -1/2``."""
    B = _bernoulli(int(m))
    return list(B) if exact else np.array([float(b) for b in B])


def dividends_from_shapley_interaction(I) -> np.ndarray:
    """Invert the Shapley interaction index: ``d_T = sum_{U >= T} B_{|U|-|T|} I(U)``."""
    I = as_tensor(I, float)
    return superset_transform(I, bernoulli_numbers(I.ndim))
