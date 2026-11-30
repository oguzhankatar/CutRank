"""Cut-by-cut summaries of a value tensor."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np

from ._tensor import as_tensor, unfold
from .entropy import max_renyi_entropy, renyi, renyi2_bound
from .rank import singular_values
from .transforms import mean_zero, walsh

__all__ = ["CutSummary", "cut_profile", "format_profile"]


@dataclass(frozen=True)
class CutSummary:
    k: int
    left: tuple
    eps_rank: int
    gamma: float
    renyi1: float
    renyi2: float
    renyi2_bound: float
    renyi1_max: float

    @property
    def bound_ratio(self) -> float:
        return self.renyi2 / self.renyi2_bound if np.isfinite(self.renyi2_bound) else 0.0

    def as_dict(self) -> dict:
        d = asdict(self)
        d["bound_ratio"] = self.bound_ratio
        return d


def cut_profile(V, order: Sequence[int] | None = None, eps: float = 1e-2) -> list[CutSummary]:
    """Mean-zeroed eps-rank, cross-cut share and Renyi entropies at every contiguous cut of ``order``."""
    W = mean_zero(as_tensor(V, float))
    n = W.ndim
    order = list(range(n)) if order is None else list(order)
    F = walsh(W)
    ref2 = float(np.sum(W ** 2))
    if ref2 == 0:
        raise ValueError("constant game")
    out = []
    for k in range(1, n):
        left = order[:k]
        s2 = singular_values(unfold(W, left)) ** 2
        tail = np.append(np.cumsum(s2[::-1])[::-1], 0.0)
        r = int(np.argmax(tail <= eps * ref2))
        Fu = unfold(F, left)
        gamma = float(np.sum(Fu[1:, 1:] ** 2) / ref2)
        mu = s2 / s2.sum()
        nmax = 2 ** min(k, n - k)
        out.append(CutSummary(k, tuple(left), r, gamma, renyi(mu, 1), renyi(mu, 2), renyi2_bound(gamma),
                              max_renyi_entropy(gamma, nmax, 1)))
    return out


def format_profile(profile: Sequence[CutSummary], eps: float = 1e-2) -> str:
    head = f"{'cut':>4} {'r_eps':>6} {'gamma':>7} {'S1':>7} {'S1 max':>7} {'S2':>7} {'S2 bound':>9} {'ratio':>6}"
    lines = [f"eps = {eps:g}", head, "-" * len(head)]
    for c in profile:
        lines.append(f"{c.k:>4} {c.eps_rank:>6} {c.gamma:>7.3f} {c.renyi1:>7.3f} {c.renyi1_max:>7.3f} "
                     f"{c.renyi2:>7.3f} {c.renyi2_bound:>9.3f} {c.bound_ratio:>6.2f}")
    return "\n".join(lines)
