"""Value tensors of coalitional games.

A game on players ``0, ..., n-1`` is stored as an array of shape ``(2,) * n`` whose entry
``V[x_0, ..., x_{n-1}]`` is ``v({i : x_i = 1})``. Flat arrays of length ``2**n`` are read in the same
(C) order, so player 0 is the most significant bit of the flat index.
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np

__all__ = ["as_tensor", "n_players", "from_function", "coalition_index", "coalition_of", "unfold",
           "apply_local", "split_cut"]


def as_tensor(values, dtype=None) -> np.ndarray:
    """Return ``values`` as an array of shape ``(2,) * n``.

    Accepts a flat array of length ``2**n`` or an array that already has the tensor shape. Integer
    input keeps its dtype unless ``dtype`` is given, so exact arithmetic stays available.
    """
    a = np.asarray(values)
    if a.ndim == 1:
        n = a.size.bit_length() - 1
        if n < 1 or a.size != 1 << n:
            raise ValueError(f"a flat value array needs length 2**n with n >= 1, got {a.size}")
        a = a.reshape((2,) * n)
    elif a.ndim == 0 or any(s != 2 for s in a.shape):
        raise ValueError(f"expected shape (2,)*n or (2**n,), got {a.shape}")
    if dtype is not None:
        a = a.astype(dtype, copy=False)
    elif a.dtype.kind not in "iuf":
        a = a.astype(float)
    return a


def n_players(V) -> int:
    return np.ndim(V)


def coalition_index(S: Iterable[int], n: int) -> int:
    """Flat index of coalition ``S``."""
    idx = 0
    for i in S:
        if not 0 <= i < n:
            raise ValueError(f"player {i} out of range for n = {n}")
        idx |= 1 << (n - 1 - i)
    return idx


def coalition_of(index: int, n: int) -> frozenset:
    return frozenset(i for i in range(n) if index >> (n - 1 - i) & 1)


def from_function(v: Callable[[frozenset], float], n: int, dtype=float) -> np.ndarray:
    """Tabulate a value function given on frozensets of players."""
    out = np.empty(1 << n, dtype=dtype)
    for idx in range(1 << n):
        out[idx] = v(coalition_of(idx, n))
    return out.reshape((2,) * n)


def split_cut(n: int, left: Iterable[int]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Validate a cut and return ``(L, R)`` with ``R`` the complement of ``L`` in increasing order."""
    L = tuple(int(i) for i in left)
    if len(set(L)) != len(L):
        raise ValueError("repeated player in the cut")
    if any(not 0 <= i < n for i in L):
        raise ValueError(f"cut players must lie in 0..{n - 1}")
    R = tuple(i for i in range(n) if i not in set(L))
    if not L or not R:
        raise ValueError("both sides of a cut must be nonempty")
    return L, R


def unfold(V, left: Sequence[int]) -> np.ndarray:
    """Matrix unfolding with rows indexed by the players in ``left`` (in the given order).

    Row and column 0 correspond to the empty sub-coalitions.
    """
    V = np.asarray(V)
    L, R = split_cut(V.ndim, left)
    return np.transpose(V, L + R).reshape(1 << len(L), 1 << len(R))


def apply_local(V, M) -> np.ndarray:
    """Apply the 2x2 matrix ``M`` to every mode of ``V``."""
    M = np.asarray(M)
    T = np.asarray(V)
    for ax in range(T.ndim):
        T = np.moveaxis(np.tensordot(M, T, axes=([1], [ax])), 0, ax)
    return T
