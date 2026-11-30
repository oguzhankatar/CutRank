"""Tensor trains of value tensors: rank profiles, TT-SVD, parameter counts and player-order search.

The TT ranks of a value tensor depend on the order of the players. Every contiguous cut of an order
must carry the interactions that cross it, so a good order keeps strongly interacting players together.
``optimize_order`` searches for such an order with greedy construction and local moves; ranks of cuts are
cached by the set of players on the left, so revisiting a cut costs nothing.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ._tensor import as_tensor, unfold
from .entropy import renyi
from .rank import cross_cut_dividends, matrix_rank, rank_mod_p, singular_values
from .transforms import mean_zero

__all__ = ["TensorTrain", "tt_svd", "rank_profile", "tt_parameters", "tt_parameter_bounds", "OrderSearch",
           "optimize_order", "random_order_ranks"]


@dataclass
class TensorTrain:
    """Tensor train with cores of shape ``(r_{k-1}, 2, r_k)``; ``order[k]`` is the player of core ``k``."""

    cores: list
    order: tuple

    @property
    def ranks(self) -> list[int]:
        return [c.shape[2] for c in self.cores[:-1]]

    @property
    def n_params(self) -> int:
        return int(sum(c.size for c in self.cores))

    def full(self) -> np.ndarray:
        T = self.cores[0]
        for c in self.cores[1:]:
            T = np.tensordot(T, c, axes=([-1], [0]))
        T = T.reshape((2,) * len(self.cores))
        return np.transpose(T, np.argsort(self.order))

    def value(self, coalition) -> float:
        S = set(coalition)
        v = np.ones((1, 1))
        for p, c in zip(self.order, self.cores):
            v = v @ c[:, 1 if p in S else 0, :]
        return float(v[0, 0])


def tt_svd(V, order: Sequence[int] | None = None, rel_eps: float = 0.0,
           max_rank: int | None = None) -> TensorTrain:
    """TT-SVD (Oseledets 2011). With ``rel_eps = 0`` the result is exact and its ranks are the cut ranks
    of the order; otherwise the relative Frobenius error is at most ``rel_eps``."""
    V = as_tensor(V, float)
    n = V.ndim
    order = tuple(range(n)) if order is None else tuple(order)
    if sorted(order) != list(range(n)):
        raise ValueError("order must be a permutation of the players")
    T = np.transpose(V, order)
    delta2 = (rel_eps * np.linalg.norm(T)) ** 2 / max(n - 1, 1)
    cores, r = [], 1
    C = T.reshape(1, -1)
    for _ in range(n - 1):
        C = C.reshape(r * 2, -1)
        U, s, Vt = np.linalg.svd(C, full_matrices=False)
        if rel_eps > 0:
            tail = np.append(np.cumsum((s ** 2)[::-1])[::-1], 0.0)
            rk = max(1, int(np.argmax(tail <= delta2)))
        else:
            rk = max(1, int(np.sum(s > 4 * max(C.shape) * np.finfo(float).eps * (s[0] if s.size else 0))))
        if max_rank is not None:
            rk = min(rk, max_rank)
        cores.append(U[:, :rk].reshape(r, 2, rk))
        C = s[:rk, None] * Vt[:rk]
        r = rk
    cores.append(C.reshape(r, 2, 1))
    return TensorTrain(cores, order)


def tt_parameters(ranks: Sequence[int]) -> int:
    """Parameter count ``sum_k 2 r_{k-1} r_k`` of a TT with bond dimensions ``ranks`` (``r_0 = r_n = 1``)."""
    r = [1, *ranks, 1]
    return int(sum(2 * r[k] * r[k + 1] for k in range(len(r) - 1)))


def _prefix_rank_fn(V, eps, centered, exact):
    W = mean_zero(V) if centered else as_tensor(V)
    ref = np.linalg.norm(W)
    n = W.ndim

    def stats(prefix):
        M = unfold(W, prefix)
        if exact:
            return rank_mod_p(M), 0.0
        s = singular_values(M)
        if eps is None:
            r = int(np.sum(s > 4 * max(M.shape) * np.finfo(float).eps * (s[0] if s.size else 0)))
        else:
            tail = np.append(np.cumsum((s ** 2)[::-1])[::-1], 0.0)
            r = int(np.argmax(tail <= eps * ref ** 2))
        tot = np.sum(s ** 2)
        return r, (renyi(s ** 2 / tot, 2) if tot > 0 else 0.0)

    return stats, n


def rank_profile(V, order: Sequence[int] | None = None, eps: float | None = None, centered: bool = False,
                 exact: bool | None = None) -> list[int]:
    """Bond dimensions ``chi_k`` of the cuts ``{order[:k]} | {order[k:]}``, ``k = 1, ..., n-1``.

    ``eps`` switches to eps-ranks relative to the Frobenius norm of the whole tensor (mean-zeroed if
    ``centered``). Integer games use exact ranks unless ``exact=False``.
    """
    V = as_tensor(V)
    if exact is None:
        exact = V.dtype.kind in "iu" and eps is None and not centered
    order = list(range(V.ndim)) if order is None else list(order)
    stats, n = _prefix_rank_fn(V, eps, centered, exact)
    return [stats(order[:k])[0] for k in range(1, n)]


def tt_parameter_bounds(V, order: Sequence[int] | None = None) -> tuple[int, int, int]:
    """``(P_min, lower, upper)`` for the smallest exact TT of ``V`` in the given order.

    ``P_min`` comes from the cut ranks; the bounds use only the cross-cut dividend ranks ``c_k``, with
    ``max(1, c_k) <= chi_k <= min(c_k + 2, 2^k, 2^{n-k})``.
    """
    V = as_tensor(V)
    n = V.ndim
    order = list(range(n)) if order is None else list(order)
    exact = V.dtype.kind in "iu"
    rank = rank_mod_p if exact else matrix_rank
    chi = rank_profile(V, order, exact=exact)
    c = [rank(cross_cut_dividends(V, order[:k])) for k in range(1, n)]
    lo = [max(1, ck) for ck in c]
    hi = [min(ck + 2, 2 ** k, 2 ** (n - k)) for k, ck in enumerate(c, start=1)]
    return tt_parameters(chi), tt_parameters(lo), tt_parameters(hi)


@dataclass
class OrderSearch:
    order: tuple
    ranks: list
    params: int
    natural_ranks: list
    natural_params: int
    evaluations: int = field(default=0)

    @property
    def gain(self) -> float:
        """Parameter count of the natural order divided by that of the found order."""
        return self.natural_params / self.params


def optimize_order(V, eps: float | None = 1e-2, centered: bool = True, sweeps: int = 20,
                   start: Sequence[int] | None = None) -> OrderSearch:
    """Search a player order with a small TT.

    The objective is the TT parameter count ``sum 2 r_{k-1} r_k`` of the eps-ranks (exact ranks with
    ``eps=None``); ties are broken by the summed Renyi-2 entropy of the cuts. Every player is tried as the
    first one of a greedy order, which then adds the player that keeps the next cut smallest. The best
    greedy order is improved by moving single players to other positions until no move helps. The
    natural order (or ``start``) is returned if nothing better is found.
    """
    V = as_tensor(V)
    stats, n = _prefix_rank_fn(V, eps, centered, exact=False)
    cache = {}

    def cut(prefix):
        key = frozenset(prefix)
        if key not in cache:
            cache[key] = stats(sorted(key))
        return cache[key]

    def score(order):
        st = [cut(order[:k]) for k in range(1, n)]
        return tt_parameters([r for r, _ in st]), sum(h for _, h in st)

    def greedy(first):
        order, rest = [first], set(range(n)) - {first}
        while len(rest) > 1:
            p = min(sorted(rest), key=lambda q: cut(order + [q]))
            order.append(p)
            rest.remove(p)
        return order + list(rest)

    base = list(range(n)) if start is None else list(start)
    order, cur = base, score(base)
    for first in range(n):
        cand = greedy(first)
        sc = score(cand)
        if sc < cur:
            order, cur = cand, sc

    for _ in range(sweeps):
        improved = False
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                cand = order.copy()
                cand.insert(j, cand.pop(i))
                sc = score(cand)
                if sc < cur:
                    order, cur, improved = cand, sc, True
        if not improved:
            break
    ranks = [cut(order[:k])[0] for k in range(1, n)]
    nat = [cut(base[:k])[0] for k in range(1, n)]
    return OrderSearch(tuple(order), ranks, tt_parameters(ranks), nat, tt_parameters(nat), len(cache))


def random_order_ranks(V, n_orders: int = 50, eps: float | None = 1e-2, centered: bool = True,
                       rng=None) -> np.ndarray:
    """Largest bond dimension of ``n_orders`` uniformly random player orders."""
    rng = np.random.default_rng(rng)
    V = as_tensor(V)
    stats, n = _prefix_rank_fn(V, eps, centered, exact=False)
    out = []
    for _ in range(n_orders):
        order = list(rng.permutation(n))
        out.append(max(stats(order[:k])[0] for k in range(1, n)))
    return np.array(out)
