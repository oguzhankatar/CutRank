"""Standard coalitional games as value tensors, with their exact cut ranks where a closed form exists."""
from __future__ import annotations

from itertools import combinations
from typing import Iterable, Mapping

import numpy as np

from ._tensor import coalition_index, split_cut
from .transforms import values_from_dividends

__all__ = ["from_dividends", "unanimity", "additive", "pairwise", "multiplicative", "symmetric", "threshold",
           "majority", "exactly", "glove", "random_game", "symmetric_cut_rank", "threshold_cut_rank",
           "exactly_cut_rank", "glove_cut_rank", "additive_cut_rank", "pairwise_cut_rank_bounds"]


def _popcounts(n: int) -> np.ndarray:
    return np.array([bin(i).count("1") for i in range(1 << n)])


def from_dividends(div: Mapping[Iterable[int], float], n: int, dtype=float) -> np.ndarray:
    """Game with the given Harsanyi dividends (coalitions not listed have dividend zero)."""
    D = np.zeros(1 << n, dtype=dtype)
    for T, d in div.items():
        D[coalition_index(T, n)] += d
    return values_from_dividends(D.reshape((2,) * n))


def unanimity(n: int, T: Iterable[int]) -> np.ndarray:
    """``u_T(S) = 1[T <= S]``."""
    return from_dividends({tuple(T): 1}, n, dtype=np.int64)


def additive(weights, c: float = 0.0) -> np.ndarray:
    """``v(S) = c + sum_{i in S} w_i``."""
    w = np.asarray(weights)
    n = w.size
    div = {(i,): w[i] for i in range(n)}
    div[()] = c
    dtype = np.int64 if w.dtype.kind in "iu" and float(c).is_integer() else float
    return from_dividends(div, n, dtype)


def pairwise(W, a=None, c: float = 0.0) -> np.ndarray:
    """``v(S) = c + sum_{i in S} a_i + sum_{{i,j} <= S} W_ij`` for a symmetric weight matrix ``W``.

    With ``a = 0`` and ``c = 0`` this is the weighted graph game of Deng and Papadimitriou.
    """
    W = np.asarray(W)
    n = W.shape[0]
    a = np.zeros(n) if a is None else np.asarray(a)
    div = {(): c}
    div.update({(i,): a[i] for i in range(n)})
    div.update({(i, j): W[i, j] for i, j in combinations(range(n), 2) if W[i, j] != 0})
    exact = W.dtype.kind in "iu" and a.dtype.kind in "iu" and float(c).is_integer()
    return from_dividends(div, n, np.int64 if exact else float)


def multiplicative(a) -> np.ndarray:
    """``v(S) = prod_{i in S} a_i - 1``; every dividend is nonzero when all ``a_i != 1``, yet the cut
    rank is two at every cut."""
    a = np.asarray(a)
    T = np.ones(())
    for ai in a:
        T = np.multiply.outer(T, np.array([1, ai]))
    return T - 1


def symmetric(g) -> np.ndarray:
    """``v(S) = g(|S|)`` for a sequence ``g`` of length ``n + 1``."""
    g = np.asarray(g)
    n = g.size - 1
    return g[_popcounts(n)].reshape((2,) * n)


def threshold(n: int, q: int) -> np.ndarray:
    """``v(S) = 1[|S| >= q]``."""
    return symmetric((np.arange(n + 1) >= q).astype(np.int64))


def majority(n: int) -> np.ndarray:
    return threshold(n, n // 2 + 1)


def exactly(n: int, w: int) -> np.ndarray:
    """``v(S) = 1[|S| = w]``; read as a quantum state this is the Dicke state ``|D^n_w>``."""
    return symmetric((np.arange(n + 1) == w).astype(np.int64))


def glove(n: int, left: Iterable[int]) -> np.ndarray:
    """Players in ``left`` hold left gloves, the others right gloves; ``v(S)`` is the number of pairs."""
    L, R = split_cut(n, left)
    idx = np.arange(1 << n)

    def count(players):
        m = coalition_index(players, n)
        return np.array([bin(i & m).count("1") for i in idx])

    return np.minimum(count(L), count(R)).reshape((2,) * n)


def random_game(n: int, degree: int | None = None, density: float = 1.0, integer: bool = False,
                rng=None) -> np.ndarray:
    """Game with random dividends on coalitions of size at most ``degree`` (all sizes by default)."""
    rng = np.random.default_rng(rng)
    pc = _popcounts(n)
    mask = np.ones(1 << n, bool) if degree is None else pc <= degree
    mask &= rng.random(1 << n) < density
    if integer:
        D = np.where(mask, rng.integers(-3, 4, 1 << n), 0).astype(np.int64)
    else:
        D = np.where(mask, rng.standard_normal(1 << n), 0.0)
    return values_from_dividends(D.reshape((2,) * n))


def symmetric_cut_rank(g, a: int, b: int, tol: float | None = None) -> int:
    """Cut rank of ``v(S) = g(|S|)`` at any cut with ``|L| = a``: the rank of the Hankel matrix ``g(s+t)``."""
    g = np.asarray(g, dtype=float)
    H = np.array([[g[s + t] for t in range(b + 1)] for s in range(a + 1)])
    return int(np.linalg.matrix_rank(H, tol=tol))


def threshold_cut_rank(n: int, q: int, a: int, b: int) -> int:
    return 1 + min(q, n - q, a, b) if 0 <= q <= n else 0


def exactly_cut_rank(n: int, w: int, a: int, b: int) -> int:
    return 1 + min(w, n - w, a, b) if 0 <= w <= n else 0


def glove_cut_rank(a: int, b: int) -> int:
    """Cut rank of the glove game at the cut between left- and right-glove holders."""
    return min(a, b)


def additive_cut_rank(weights, left, c: float = 0.0) -> int:
    w = np.asarray(weights)
    L, R = split_cut(w.size, left)
    nzL, nzR = np.any(w[list(L)] != 0), np.any(w[list(R)] != 0)
    if nzL and nzR:
        return 2
    return int(nzL or nzR or c != 0)


def pairwise_cut_rank_bounds(W, left) -> tuple[int, int]:
    """``(rank W_LR, rank W_LR + 2)``: the cut rank of a pairwise game lies in this interval."""
    W = np.asarray(W, dtype=float)
    L, R = split_cut(W.shape[0], left)
    r = int(np.linalg.matrix_rank(W[np.ix_(L, R)])) if L and R else 0
    return r, r + 2
