from itertools import combinations

import numpy as np

import cutrank as cr
from cutrank import games


def _all_cuts(n):
    for k in range(1, n):
        for L in combinations(range(n), k):
            yield list(L)


def test_threshold_and_exactly():
    for n in range(2, 9):
        for q in range(n + 1):
            Vt, Ve = games.threshold(n, q), games.exactly(n, q)
            for L in _all_cuts(n):
                a, b = len(L), n - len(L)
                assert cr.cut_rank(Vt, L) == games.threshold_cut_rank(n, q, a, b)
                assert cr.cut_rank(Ve, L) == games.exactly_cut_rank(n, q, a, b)


def test_threshold_dividend_count():
    n, q = 9, 4
    D = cr.dividends(games.threshold(n, q)).reshape(-1)
    from math import comb
    assert np.count_nonzero(D) == sum(comb(n, t) for t in range(q, n + 1))


def test_symmetric_games():
    rng = np.random.default_rng(0)
    for n in range(3, 9):
        g = rng.standard_normal(n + 1)
        V = games.symmetric(g)
        for L in _all_cuts(n):
            a, b = len(L), n - len(L)
            assert cr.cut_rank(V, L) == games.symmetric_cut_rank(g, a, b) == min(a, b) + 1


def test_glove():
    for a in range(1, 6):
        for b in range(1, 6):
            V = games.glove(a + b, range(a))
            D = cr.dividends(V).reshape(-1)
            assert cr.cut_rank(V, list(range(a))) == games.glove_cut_rank(a, b)
            assert np.count_nonzero(D) == (2 ** a - 1) * (2 ** b - 1)


def test_additive_and_pairwise():
    rng = np.random.default_rng(1)
    for _ in range(40):
        n = int(rng.integers(3, 8))
        w = rng.integers(-2, 3, n) * (rng.random(n) < 0.6)
        c = int(rng.integers(-1, 2))
        V = games.additive(w, c)
        W = np.triu(rng.integers(-2, 3, (n, n)) * (rng.random((n, n)) < 0.4), 1)
        W = W + W.T
        P = games.pairwise(W, a=rng.integers(-2, 3, n))
        for L in _all_cuts(n):
            assert cr.cut_rank(V, L) == games.additive_cut_rank(w, L, c)
            lo, hi = games.pairwise_cut_rank_bounds(W, L)
            assert lo <= cr.cut_rank(P, L) <= hi


def test_path_game_order_matters():
    n = 10
    W = np.zeros((n, n), int)
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1
    V = games.pairwise(W)
    assert max(cr.rank_profile(V)) <= 3
    odd_even = list(range(0, n, 2)) + list(range(1, n, 2))
    assert cr.rank_profile(V, odd_even)[n // 2 - 1] >= n // 2


def test_from_function_matches_constructor():
    V1 = cr.from_function(lambda S: float(len(S) >= 3), 6)
    assert np.array_equal(V1, games.threshold(6, 3).astype(float))
