"""Exact and numerical cut ranks.

For a cut ``L | R`` the cut rank ``chi`` is the rank of the unfolding ``V_(L|R)``; it equals the smallest
tensor-train (TT/MPS) bond dimension at that cut. In the dividend basis the unfolding splits into a
boundary part of rank at most two and the cross-cut dividend matrix ``C`` (dividends of coalitions that
meet both sides), so that ``rank C <= chi <= rank C + 2`` over every field.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._tensor import as_tensor, split_cut, unfold
from .transforms import dividends, mean_zero, shapley_interaction, walsh

__all__ = ["DEFAULT_PRIME", "rank_mod_p", "matrix_rank", "singular_values", "threshold_rank", "eps_rank",
           "dividend_unfolding", "cross_cut_dividends", "fourier_unfolding", "cross_cut_fourier", "cut_rank",
           "CutRank", "analyze_cut", "SiiRank", "shapley_interaction_rank"]

DEFAULT_PRIME = 1_000_000_007


def rank_mod_p(M, p: int = DEFAULT_PRIME) -> int:
    """Rank of an integer matrix over GF(p) (``p < 3.03e9`` so products fit in int64).

    Reduction modulo ``p`` cannot raise the rank, so this is a lower bound on the rank over the
    rationals and equals it for all but finitely many primes.
    """
    A = np.asarray(M)
    if A.dtype.kind == "f":
        if not np.all(np.isfinite(A)) or np.any(A != np.round(A)):
            raise ValueError("rank_mod_p needs an integer-valued matrix")
    A = np.mod(A.astype(np.int64), p)
    rows, cols = A.shape
    r = 0
    for c in range(cols):
        if r == rows:
            break
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0:
            continue
        piv = r + nz[0]
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        A[r] = A[r] * pow(int(A[r, c]), p - 2, p) % p
        below = A[r + 1:, c].copy()
        if np.any(below):
            A[r + 1:] = (A[r + 1:] - below[:, None] * A[r]) % p
        r += 1
    return r


def singular_values(M) -> np.ndarray:
    return np.linalg.svd(np.asarray(M, dtype=float), compute_uv=False)


def matrix_rank(M, tol: float | None = None, ref_norm: float | None = None) -> int:
    """Floating-point rank with tolerance ``4 max(m, n) eps ref_norm`` (``ref_norm`` defaults to the
    spectral norm of ``M``)."""
    s = singular_values(M)
    if s.size == 0 or s[0] == 0:
        return 0
    if tol is None:
        ref = s[0] if ref_norm is None else ref_norm
        tol = 4 * max(np.shape(M)) * np.finfo(float).eps * ref
    return int(np.sum(s > tol))


def threshold_rank(M, tau: float) -> int:
    """Number of singular values above ``tau``."""
    return int(np.sum(singular_values(M) > tau))


def eps_rank(M, eps: float, ref_norm: float | None = None) -> int:
    """Smallest ``r`` with tail energy ``sum_{k > r} sigma_k^2 <= eps * ref_norm^2``.

    ``ref_norm`` defaults to the Frobenius norm of ``M``.
    """
    s = singular_values(M)
    ref = np.sqrt(np.sum(s ** 2)) if ref_norm is None else float(ref_norm)
    tail = np.append(np.cumsum((s ** 2)[::-1])[::-1], 0.0)
    return int(np.argmax(tail <= eps * ref ** 2))


def dividend_unfolding(V, left) -> np.ndarray:
    return unfold(dividends(V), left)


def cross_cut_dividends(V, left) -> np.ndarray:
    """Matrix ``C`` of dividends ``d_{T_L u T_R}`` with ``T_L, T_R`` nonempty."""
    return dividend_unfolding(V, left)[1:, 1:]


def fourier_unfolding(V, left, centered: bool = True) -> np.ndarray:
    V = mean_zero(V) if centered else as_tensor(V, float)
    return unfold(walsh(V), left)


def cross_cut_fourier(V, left, centered: bool = True) -> np.ndarray:
    """Cross-cut block of the Walsh-Hadamard unfolding (coefficients that straddle the cut)."""
    return fourier_unfolding(V, left, centered)[1:, 1:]


def _rank(M, exact: bool, ref_norm=None) -> int:
    return rank_mod_p(M) if exact else matrix_rank(M, ref_norm=ref_norm)


def _is_integer(V) -> bool:
    return np.asarray(V).dtype.kind in "iu"


def cut_rank(V, left, exact: bool | None = None, eps: float | None = None) -> int:
    """Cut rank ``chi = rank V_(L|R)``.

    Integer games use exact rank over GF(p) unless ``exact=False``. With ``eps`` the eps-rank of the
    unfolding (relative to its Frobenius norm) is returned instead.
    """
    V = as_tensor(V)
    M = unfold(V, left)
    if eps is not None:
        return eps_rank(M, eps)
    if exact is None:
        exact = _is_integer(V)
    return _rank(M, exact, ref_norm=np.linalg.norm(M, 2) if not exact else None)


@dataclass(frozen=True)
class CutRank:
    left: tuple
    right: tuple
    chi: int
    rank_cross: int
    exact: bool

    @property
    def gap(self) -> int:
        return self.chi - self.rank_cross

    @property
    def bounds(self) -> tuple[int, int]:
        """Interval ``[rank C, rank C + 2]`` that must contain ``chi``."""
        return self.rank_cross, self.rank_cross + 2


def analyze_cut(V, left, exact: bool | None = None) -> CutRank:
    """Cut rank and rank of the cross-cut dividend matrix at one cut."""
    V = as_tensor(V)
    L, R = split_cut(V.ndim, left)
    if exact is None:
        exact = _is_integer(V)
    Vu = unfold(V, L)
    Du = dividend_unfolding(V, L)
    ref = None if exact else max(np.linalg.norm(Vu, 2), np.linalg.norm(Du, 2))
    return CutRank(L, R, _rank(Vu, exact, ref), _rank(Du[1:, 1:], exact, ref), exact)


@dataclass(frozen=True)
class SiiRank:
    chi: int
    rank_sii: int
    factor: int

    @property
    def interval(self) -> tuple[float, int]:
        """Range allowed for ``rank_sii`` given ``chi``: ``chi / factor <= rank_sii <= factor * chi``."""
        return self.chi / self.factor, self.factor * self.chi


def shapley_interaction_rank(V, left) -> SiiRank:
    """Rank of the Shapley-interaction unfolding next to ``chi``.

    The two ranks determine each other up to the factor ``min(|L|, |R|) + 1`` in both directions, and
    both factors are attained (by ``u_[N]`` and by the game whose interaction index is ``1[T = N]``).
    """
    V = as_tensor(V, float)
    L, R = split_cut(V.ndim, left)
    Iu = unfold(shapley_interaction(V), L)
    Vu = unfold(V, L)
    return SiiRank(matrix_rank(Vu), matrix_rank(Iu), min(len(L), len(R)) + 1)
