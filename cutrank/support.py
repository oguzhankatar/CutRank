"""Generic cut rank of games whose dividends vanish outside a given family of coalitions.

If ``d_T = 0`` for ``T`` outside a family ``F``, the cut rank is at most the matching number of the
bipartite graph with an edge ``(T & L, T & R)`` for every ``T`` in ``F``, and equals it for generic values
of the remaining dividends. For games of degree at most ``k`` the matching numbers have the closed
forms ``kappa_k`` (cut rank) and ``rho_k`` (cross-cut dividend rank).
"""
from __future__ import annotations

from math import comb
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from ._tensor import split_cut

__all__ = ["kappa", "rho", "degree_k_cut_rank", "generic_cut_rank"]


def _partial(m: int, lo: int, hi: int) -> int:
    return sum(comb(m, j) for j in range(lo, hi + 1))


def kappa(a: int, b: int, k: int) -> int:
    """Generic cut rank of games of degree at most ``k`` at a cut with ``|L| = a``, ``|R| = b``."""
    return min(_partial(a, 0, t - 1) + _partial(b, 0, k - t) for t in range(0, k + 2))


def rho(a: int, b: int, k: int) -> int:
    """Generic rank of the cross-cut dividend matrix of games of degree at most ``k``."""
    if k < 2:
        return 0
    return min(_partial(a, 1, t - 1) + _partial(b, 1, k - t) for t in range(1, k + 1))


def degree_k_cut_rank(a: int, b: int, k: int) -> tuple[int, int]:
    return kappa(a, b, k), rho(a, b, k)


def _sub_index(T, players) -> int:
    idx = 0
    m = len(players)
    for j, p in enumerate(players):
        if p in T:
            idx |= 1 << (m - 1 - j)
    return idx


def _matching(edges, n_rows: int, n_cols: int) -> int:
    if not edges:
        return 0
    r, c = zip(*edges)
    G = csr_matrix((np.ones(len(r), dtype=np.int8), (r, c)), shape=(n_rows, n_cols))
    return int(np.sum(maximum_bipartite_matching(G, perm_type="column") >= 0))


def generic_cut_rank(support: Iterable[Iterable[int]], n: int, left) -> tuple[int, int]:
    """Generic ``(chi, rank C)`` for dividends supported on ``support`` (a family of coalitions).

    Both numbers are upper bounds for every game with that support and are attained with probability
    one when the dividends on the support are drawn from a continuous distribution.
    """
    L, R = split_cut(n, left)
    edges, cross = set(), set()
    for T in support:
        T = set(T)
        e = (_sub_index(T, L), _sub_index(T, R))
        edges.add(e)
        if e[0] and e[1]:
            cross.add(e)
    shape = (1 << len(L), 1 << len(R))
    return _matching(sorted(edges), *shape), _matching(sorted(cross), *shape)
