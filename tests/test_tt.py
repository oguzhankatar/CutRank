import numpy as np

import cutrank as cr
from cutrank import games


def test_tt_svd_exact():
    rng = np.random.default_rng(0)
    for n in range(2, 10):
        V = games.random_game(n, degree=3, rng=rng)
        order = rng.permutation(n)
        tt = cr.tt_svd(V, order)
        assert np.allclose(tt.full(), V)
        assert tt.ranks == cr.rank_profile(V, order)
        assert tt.n_params == cr.tt_parameters(tt.ranks)
        S = set(rng.choice(n, size=n // 2, replace=False).tolist())
        assert np.isclose(tt.value(S), V.reshape(-1)[cr.coalition_index(S, n)])


def test_tt_svd_truncation_error():
    rng = np.random.default_rng(1)
    V = games.random_game(10, rng=rng)
    for eps in (0.3, 0.1, 0.01):
        tt = cr.tt_svd(V, rel_eps=eps)
        assert np.linalg.norm(tt.full() - V) <= eps * np.linalg.norm(V) * (1 + 1e-9)


def test_parameter_bounds():
    rng = np.random.default_rng(2)
    for _ in range(20):
        n = int(rng.integers(4, 9))
        V = games.random_game(n, degree=int(rng.integers(1, n + 1)), density=0.5, integer=True, rng=rng)
        if not np.any(V):
            continue
        order = rng.permutation(n)
        p, lo, hi = cr.tt_parameter_bounds(V, order)
        assert lo <= p <= hi
        assert p == cr.tt_svd(V.astype(float), order).n_params


def test_unanimity_and_multiplicative_parameters():
    n = 8
    assert cr.tt_parameter_bounds(games.unanimity(n, [1, 4, 6]))[0] == 2 * n
    assert cr.tt_parameter_bounds(games.multiplicative(np.arange(2, n + 2)))[0] == 8 * n - 8


def test_order_search_recovers_hidden_chain():
    n = 12
    W = np.zeros((n, n))
    for i in range(n - 1):
        W[i, i + 1] = W[i + 1, i] = 1.0 + 0.1 * i
    V = games.pairwise(W)
    best = cr.tt_parameters(cr.rank_profile(V, eps=None, centered=True))
    rng = np.random.default_rng(3)
    for _ in range(5):
        Vs = np.transpose(V, rng.permutation(n))
        res = cr.optimize_order(Vs, eps=None)
        assert res.params == best <= res.natural_params
        assert max(res.ranks) <= 3


def test_order_search_never_worse_than_start():
    rng = np.random.default_rng(4)
    for _ in range(10):
        V = games.random_game(8, degree=3, density=0.4, rng=rng)
        res = cr.optimize_order(V, eps=1e-2)
        assert res.params <= res.natural_params
        assert sorted(res.order) == list(range(8))


def test_random_order_ranks():
    V = games.random_game(8, degree=2, rng=5)
    r = cr.random_order_ranks(V, n_orders=10, eps=None, rng=0)
    assert r.shape == (10,) and np.all(r >= 1)
