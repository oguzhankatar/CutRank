"""Schmidt spectra, Renyi entanglement entropies and the cross-cut interaction share.

Entropies are taken on the mean-zeroed tensor, because adding a constant to a game changes the spectrum
of its unfoldings but not its interactions. ``gamma`` is the share of the variance of ``v`` carried by
Fourier-Walsh coefficients whose support meets both sides of the cut. It bounds every Renyi entropy
from above (``max_renyi_entropy``) but not from below.
"""
from __future__ import annotations

import math

import numpy as np

from ._tensor import as_tensor, split_cut, unfold
from .rank import singular_values
from .transforms import fourier_coefficients, mean_zero, walsh

__all__ = ["schmidt_spectrum", "renyi", "renyi_entropy", "cross_cut_share", "renyi2_bound",
           "max_renyi_entropy", "interaction_spectrum"]


def schmidt_spectrum(V, left, centered: bool = True) -> np.ndarray:
    """Squared normalized singular values ``mu_k = lambda_k^2`` of the unfolding (they sum to one)."""
    V = mean_zero(V) if centered else as_tensor(V, float)
    s2 = singular_values(unfold(V, left)) ** 2
    tot = s2.sum()
    if tot == 0:
        raise ValueError("the (mean-zeroed) tensor is zero; its entropy is undefined")
    return s2 / tot


def renyi(mu, alpha: float) -> float:
    """Renyi entropy (natural log) of a probability vector."""
    mu = np.asarray(mu, dtype=float)
    mu = mu[mu > 0]
    if alpha == 1:
        return float(-np.sum(mu * np.log(mu)))
    if alpha == 0:
        return float(np.log(mu.size))
    if math.isinf(alpha):
        return float(-np.log(mu.max()))
    return float(np.log(np.sum(mu ** alpha)) / (1.0 - alpha))


def renyi_entropy(V, left, alpha: float = 2.0, centered: bool = True) -> float:
    return renyi(schmidt_spectrum(V, left, centered), alpha)


def cross_cut_share(V, left) -> float:
    """``gamma = ||C^F||_F^2 / ||F_bar||_F^2``, the variance share of coefficients straddling the cut."""
    V = mean_zero(V)
    split_cut(V.ndim, left)
    F = unfold(walsh(V), left)
    tot = np.sum(F ** 2)
    if tot == 0:
        raise ValueError("constant game: gamma is undefined")
    return float(np.sum(F[1:, 1:] ** 2) / tot)


def renyi2_bound(gamma: float) -> float:
    """``ln 2 - 2 ln(1 - gamma)``, an upper bound on the Renyi-2 entropy for ``gamma < 1``."""
    if gamma >= 1:
        return math.inf
    return math.log(2.0) - 2.0 * math.log1p(-gamma)


def max_renyi_entropy(gamma: float, n: int, alpha: float = 2.0) -> float:
    """Largest Renyi-``alpha`` entropy at cross-cut share ``gamma`` for an unfolding of rank at most ``n``.

    The value is attained for ``n = 2**min(|L|, |R|) >= 4`` and ``gamma <= 1 - 2/n``; above that
    share it remains an upper bound. For ``alpha > 1`` it stays below
    ``ln 2 - alpha/(alpha-1) ln(1-gamma)`` for every ``n``; for ``alpha <= 1`` it grows like
    ``gamma ln n``.
    """
    if not 0 <= gamma <= 1:
        raise ValueError("gamma must lie in [0, 1]")
    if n < 2:
        raise ValueError("n must be at least 2")
    g = min(gamma, 1.0 - 2.0 / n)
    m = n - 2
    if alpha == 1:
        h = 0.0 if g in (0.0, 1.0) else -g * math.log(g) - (1 - g) * math.log(1 - g)
        return (1 - g) * math.log(2.0) + h + (g * math.log(m) if m > 0 and g > 0 else 0.0)
    if math.isinf(alpha):
        return math.log(2.0) - math.log1p(-g)
    terms = 2.0 ** (1 - alpha) * (1 - g) ** alpha
    if m > 0 and g > 0:
        terms += m ** (1 - alpha) * g ** alpha
    return math.log(terms) / (1 - alpha)


def interaction_spectrum(V) -> np.ndarray:
    """Share of the variance of ``v`` carried by interactions of each order ``|T| = 0, ..., n``.

    Entry 0 is always zero; the entries sum to one for a non-constant game.
    """
    c = fourier_coefficients(as_tensor(V, float)).reshape(-1)
    n = np.ndim(V)
    order = np.array([bin(i).count("1") for i in range(1 << n)])
    e = np.bincount(order, weights=c ** 2, minlength=n + 1)
    e[0] = 0.0
    tot = e.sum()
    return e / tot if tot > 0 else e
