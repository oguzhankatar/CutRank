from itertools import combinations
from math import factorial

import numpy as np

import cutrank as cr
from cutrank import games
from cutrank._tensor import coalition_of


def _subsets(S):
    S = sorted(S)
    for k in range(len(S) + 1):
        yield from (frozenset(c) for c in combinations(S, k))


def test_moebius_roundtrip_integer():
    V = games.random_game(7, integer=True, rng=1)
    D = cr.dividends(V)
    assert D.dtype.kind == "i"
    assert np.array_equal(cr.values_from_dividends(D), V)


def test_dividends_match_definition():
    rng = np.random.default_rng(2)
    V = rng.standard_normal((2,) * 5)
    D = cr.dividends(V).reshape(-1)
    flat = V.reshape(-1)
    for idx in range(32):
        T = coalition_of(idx, 5)
        ref = sum((-1) ** (len(T) - len(U)) * flat[cr.coalition_index(U, 5)] for U in _subsets(T))
        assert np.isclose(D[idx], ref)


def test_walsh_is_orthonormal_and_coefficients():
    rng = np.random.default_rng(3)
    V = rng.standard_normal((2,) * 6)
    F = cr.walsh(V)
    assert np.isclose(np.linalg.norm(F), np.linalg.norm(V))
    assert np.allclose(cr.walsh(F), V)
    c = cr.fourier_coefficients(V).reshape(-1)
    flat = V.reshape(-1)
    for s in (0, 5, 63):
        ref = sum((-1) ** bin(s & x).count("1") * flat[x] for x in range(64)) / 64
        assert np.isclose(c[s], ref)


def test_banzhaf_definition():
    rng = np.random.default_rng(4)
    n = 5
    V = rng.standard_normal((2,) * n)
    flat = V.reshape(-1)
    I = cr.banzhaf_interaction(V).reshape(-1)
    for idx in range(1 << n):
        T = coalition_of(idx, n)
        rest = frozenset(range(n)) - T
        tot = 0.0
        for S in _subsets(rest):
            tot += sum((-1) ** (len(T) - len(W)) * flat[cr.coalition_index(S | W, n)] for W in _subsets(T))
        assert np.isclose(I[idx], tot / 2 ** (n - len(T)))


def test_shapley_interaction_definition_and_inverse():
    rng = np.random.default_rng(5)
    n = 5
    V = rng.standard_normal((2,) * n)
    flat = V.reshape(-1)
    I = cr.shapley_interaction(V)
    for idx in range(1 << n):
        T = coalition_of(idx, n)
        rest = frozenset(range(n)) - T
        tot = 0.0
        for S in _subsets(rest):
            w = factorial(n - len(S) - len(T)) * factorial(len(S)) / factorial(n - len(T) + 1)
            tot += w * sum((-1) ** (len(T) - len(W)) * flat[cr.coalition_index(S | W, n)] for W in _subsets(T))
        assert np.isclose(I.reshape(-1)[idx], tot)
    assert np.allclose(cr.dividends_from_shapley_interaction(I), cr.dividends(V))


def test_shapley_values_are_singleton_interactions():
    w = np.array([1.0, -2.0, 0.5, 3.0])
    I = cr.shapley_interaction(games.additive(w)).reshape(-1)
    assert np.allclose([I[cr.coalition_index([i], 4)] for i in range(4)], w)


def test_bernoulli_numbers():
    B = cr.transforms.bernoulli_numbers(8, exact=True)
    assert [str(b) for b in B] == ["1", "-1/2", "1/6", "0", "-1/30", "0", "1/42", "0", "-1/30"]
