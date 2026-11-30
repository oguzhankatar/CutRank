import numpy as np

import cutrank as cr
from cutrank import games


def _cuts(n, rng, count):
    for _ in range(count):
        k = int(rng.integers(1, n))
        yield sorted(rng.choice(n, size=k, replace=False).tolist())


def test_rank_mod_p_matches_float_rank():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = int(rng.integers(0, 6))
        M = rng.integers(-4, 5, (9, r)) @ rng.integers(-4, 5, (r, 11))
        assert cr.rank_mod_p(M) == np.linalg.matrix_rank(M.astype(float))


def test_cut_rank_sandwich_exact():
    rng = np.random.default_rng(1)
    for it in range(60):
        n = 4 + it % 5
        V = games.random_game(n, degree=int(rng.integers(1, n + 1)), density=float(rng.uniform(0.2, 1)),
                              integer=True, rng=rng)
        for L in _cuts(n, rng, 3):
            c = cr.analyze_cut(V, L)
            assert c.exact
            lo, hi = c.bounds
            assert lo <= c.chi <= hi


def test_cut_rank_sandwich_float():
    rng = np.random.default_rng(2)
    for it in range(40):
        n = 5 + it % 4
        V = games.random_game(n, degree=int(rng.integers(1, n + 1)), rng=rng)
        for L in _cuts(n, rng, 3):
            c = cr.analyze_cut(V, L)
            assert c.rank_cross <= c.chi <= c.rank_cross + 2


def test_all_gaps_occur():
    n, L = 6, [0, 1, 2]
    gaps = {cr.analyze_cut(games.unanimity(n, [1, 2, 4]), L).gap,
            cr.analyze_cut(games.multiplicative([3, 0, 2, 2, 3, 0]), L).gap}
    W = np.zeros((6, 6), int)
    for i, j in [(0, 3), (1, 4), (2, 5), (0, 1), (3, 4)]:
        W[i, j] = W[j, i] = 1
    gaps.add(cr.analyze_cut(games.pairwise(W, a=np.ones(6, int)), L).gap)
    assert gaps == {0, 1, 2}


def test_multiplicative_dense_but_rank_two():
    V = games.multiplicative([3, -1, 2, 5, 0, 2, 4])
    D = cr.dividends(V).reshape(-1)
    assert np.all(D[1:] != 0)
    for k in range(1, 7):
        c = cr.analyze_cut(V, list(range(k)))
        assert (c.chi, c.rank_cross) == (2, 1)


def test_eps_rank_and_fourier_sandwich():
    rng = np.random.default_rng(3)
    for it in range(30):
        n = 6 + it % 3
        V = games.random_game(n, rng=rng) * np.exp(-0.7 * np.arange(2 ** n)).reshape((2,) * n)
        L = sorted(rng.choice(n, size=n // 2, replace=False).tolist())
        Vu = cr.unfold(V, L)
        ref = np.linalg.norm(Vu)
        for eps in (1e-1, 1e-2, 1e-4):
            r_v = cr.eps_rank(Vu, eps, ref)
            r_c = cr.eps_rank(cr.cross_cut_fourier(V, L, centered=False), eps, ref)
            assert r_v - 2 <= r_c <= r_v


def test_shapley_interaction_rank_relation():
    rng = np.random.default_rng(4)
    for it in range(30):
        n = 4 + it % 4
        V = games.random_game(n, degree=int(rng.integers(1, n + 1)), density=0.6, rng=rng)
        L = sorted(rng.choice(n, size=int(rng.integers(1, n)), replace=False).tolist())
        s = cr.shapley_interaction_rank(V, L)
        assert s.rank_sii <= s.factor * s.chi
        assert s.chi <= s.factor * s.rank_sii


def test_shapley_interaction_rank_extremes():
    for n in range(2, 9):
        L = list(range(n // 2))
        m = min(len(L), n - len(L))
        s = cr.shapley_interaction_rank(games.unanimity(n, range(n)).astype(float), L)
        assert (s.chi, s.rank_sii) == (1, m + 1)
        I = np.zeros((2,) * n)
        I[(1,) * n] = 1.0
        V = cr.values_from_dividends(cr.dividends_from_shapley_interaction(I))
        s = cr.shapley_interaction_rank(V, L)
        assert (s.chi, s.rank_sii) == (m + 1, 1)
