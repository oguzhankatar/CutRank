import math

import numpy as np

import cutrank as cr
from cutrank import games

ALPHAS = (0.5, 1, 1.5, 2, 3, math.inf)


def test_entropy_bounds_on_random_games():
    rng = np.random.default_rng(0)
    for it in range(80):
        n = 4 + it % 5
        V = games.random_game(n, degree=int(rng.integers(1, n + 1)), density=float(rng.uniform(0.2, 1)), rng=rng)
        L = sorted(rng.choice(n, size=int(rng.integers(1, n)), replace=False).tolist())
        g = cr.cross_cut_share(V, L)
        mu = cr.schmidt_spectrum(V, L)
        assert np.isclose(mu.sum(), 1)
        assert cr.renyi(mu, 2) <= cr.renyi2_bound(g) + 1e-9
        assert mu[:2].sum() >= 1 - g - 1e-9
        nmax = 2 ** min(len(L), n - len(L))
        for a in ALPHAS:
            assert cr.renyi(mu, a) <= cr.max_renyi_entropy(g, nmax, a) + 1e-9


def test_bound_attained_at_zero_share():
    V = games.additive(np.array([1.0, 0.0, 0.0, 1.0]))
    assert np.isclose(cr.cross_cut_share(V, [0, 1]), 0)
    assert np.isclose(cr.renyi_entropy(V, [0, 1], 2), math.log(2))


def _basis_starting_with_e0(n, rng):
    A = rng.standard_normal((n, n))
    A[:, 0] = 0.0
    A[0, 0] = 1.0
    Q, _ = np.linalg.qr(A)
    return Q


def test_extremal_construction():
    n_side, gamma = 5, 0.3
    n = 2 ** n_side
    rng = np.random.default_rng(1)
    U = _basis_starting_with_e0(n, rng)
    Wm = _basis_starting_with_e0(n, rng)
    F = math.sqrt((1 - gamma) / 2) * (np.outer(U[:, 1], Wm[:, 0]) + np.outer(U[:, 0], Wm[:, 1]))
    for j in range(2, n):
        F += math.sqrt(gamma / (n - 2)) * np.outer(U[:, j], Wm[:, j])
    V = cr.walsh(F.reshape((2,) * (2 * n_side)))
    L = list(range(n_side))
    assert np.isclose(cr.cross_cut_share(V, L), gamma)
    mu = cr.schmidt_spectrum(V, L)
    for a in ALPHAS:
        assert np.isclose(cr.renyi(mu, a), cr.max_renyi_entropy(gamma, n, a))


def test_unanimity_has_large_share_but_small_entropy():
    for l in range(1, 6):
        V = games.unanimity(2 * l, range(2 * l))
        L = list(range(l))
        g = cr.cross_cut_share(V, L)
        assert np.isclose(g, (2 ** l - 1) / (2 ** l + 1))
        assert cr.renyi_entropy(V, L, 2) <= -2 * math.log(1 - 4.0 ** -l) + 1e-12


def test_interaction_spectrum():
    W = np.zeros((5, 5))
    W[0, 1] = W[1, 0] = 2.0
    spec = cr.interaction_spectrum(games.pairwise(W))
    assert np.isclose(spec.sum(), 1) and spec[0] == 0 and np.allclose(spec[3:], 0)
    spec = cr.interaction_spectrum(games.unanimity(4, range(4)))
    assert np.allclose(spec[1:], [4, 6, 4, 1] / np.sum([4, 6, 4, 1]))
