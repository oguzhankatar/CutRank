from itertools import combinations

import numpy as np

import cutrank as cr
from cutrank import games


def test_rho_two_is_min():
    for a in range(1, 9):
        for b in range(1, 9):
            assert cr.rho(a, b, 2) == min(a, b)
            assert cr.kappa(a, b, 2) <= min(a, b) + 2


def test_closed_forms_equal_matching_numbers():
    for n in range(2, 9):
        for k in range(2, n + 1):
            support = [T for m in range(k + 1) for T in combinations(range(n), m)]
            for a in range(1, n):
                chi, rc = cr.generic_cut_rank(support, n, range(a))
                assert (chi, rc) == cr.degree_k_cut_rank(a, n - a, k)


def test_generic_rank_is_attained_and_bounds_every_game():
    rng = np.random.default_rng(0)
    for _ in range(40):
        n = int(rng.integers(4, 8))
        support = [T for m in range(n + 1) for T in combinations(range(n), m) if rng.random() < 0.3]
        div = {T: rng.standard_normal() for T in support}
        V = games.from_dividends(div, n)
        Vint = games.from_dividends({T: int(rng.integers(-2, 3)) for T in support}, n, dtype=np.int64)
        L = sorted(rng.choice(n, size=int(rng.integers(1, n)), replace=False).tolist())
        chi, rc = cr.generic_cut_rank(support, n, L)
        c = cr.analyze_cut(V, L)
        assert (c.chi, c.rank_cross) == (chi, rc)
        ci = cr.analyze_cut(Vint, L)
        assert ci.chi <= chi and ci.rank_cross <= rc


def test_degree_k_random_games_attain_kappa():
    rng = np.random.default_rng(1)
    for n in range(4, 9):
        for k in range(2, n):
            V = games.random_game(n, degree=k, rng=rng)
            for a in range(1, n):
                c = cr.analyze_cut(V, range(a))
                assert (c.chi, c.rank_cross) == cr.degree_k_cut_rank(a, n - a, k)
