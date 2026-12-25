# -*- coding: utf-8 -*-
"""Additional quantities in the word order: Shapley values of the truncated tensor train, the standard TT-SVD bound, and a
null that keeps the size of every Fourier coefficient and randomises its sign.
usage: python cutextra.py --selftest
       python cutextra.py VALUES.npz OUT.npz [i/n]"""
import math
import sys

import numpy as np

import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cutstudy import RANKS, eps_rank, fourier, tt_dof  # noqa: E402

N_SIGN = 20


def shapley(V, N):
    """Shapley values of a table whose first axis is the most significant bit."""
    idx = np.arange(2 ** N)
    size = np.array([bin(i).count("1") for i in idx])
    w = np.array([math.factorial(s) * math.factorial(N - s - 1) / math.factorial(N) for s in range(N)])
    out = np.empty(N)
    for i in range(N):
        b = 1 << (N - 1 - i)
        S = idx[(idx & b) == 0]
        out[i] = np.sum(w[size[S]] * (V[S | b] - V[S]))
    return out


def tt_svd(T, ranks):
    """Table represented by the TT-SVD of T with the given ranks."""
    N = int(round(math.log2(T.size)))
    M, left, cores = T.reshape(1, -1), 1, []
    for k in range(N - 1):
        U, s, Vt = np.linalg.svd(M.reshape(left * 2, -1), full_matrices=False)
        r = min(int(ranks[k]), len(s))
        cores.append(U[:, :r].reshape(left, 2, r))
        M, left = s[:r, None] * Vt[:r], r
    A = cores[0].reshape(2, -1)
    for c in cores[1:]:
        A = np.tensordot(A, c, axes=(1, 0)).reshape(-1, c.shape[2])
    return (A @ M.reshape(left, 2)).reshape(-1)


def ranks_at(R, N):
    return [min(R, 2 ** k, 2 ** (N - k)) for k in range(1, N)]


def one(v, N, rng):
    V = v - v.mean()
    tot = float(np.sum(V ** 2))
    phi = shapley(V, N)
    F = fourier(V[None], N)[0]
    big = np.argsort(-np.abs(F), kind="stable")
    near = lambda q: (float(np.linalg.norm(q - phi) / np.linalg.norm(phi)), np.argmax(np.abs(q)) == np.argmax(np.abs(phi)))
    deg1 = near(np.array([-2 * F[1 << (N - 1 - i)] / 2 ** (N / 2) for i in range(N)]))   # additive part of the game
    sparse = []
    spec = [np.linalg.svd(V.reshape(2 ** k, -1), compute_uv=False) ** 2 for k in range(1, N)]
    std, err, ephi, top = [], [], [], []
    for R in RANKS:
        std.append(sum(float(np.sum(s[R:])) for s in spec) / tot)
        W = tt_svd(V, ranks_at(R, N))
        err.append(float(np.sum((V - W) ** 2)) / tot)
        e, t = near(shapley(W, N))
        ephi.append(e)
        top.append(t)
        G = np.zeros_like(F)                          # as many Fourier coefficients as the train has free parameters
        keep = big[:tt_dof(np.array(ranks_at(R, N)))]
        G[keep] = F[keep]
        sparse.append(near(shapley(fourier(G[None], N)[0], N)) + (1 - float(np.sum(G ** 2)) / tot,))
    m = N // 2
    rs = []
    for _ in range(N_SIGN):
        G = F * rng.choice([-1.0, 1.0], size=F.size)
        rs.append(eps_rank(np.linalg.svd(G.reshape(2 ** m, -1), compute_uv=False) ** 2, 1e-2))
    r0 = eps_rank(np.linalg.svd(F.reshape(2 ** m, -1), compute_uv=False) ** 2, 1e-2)
    return std, err, ephi, top, r0, rs, deg1, sparse


def selftest():
    rng = np.random.default_rng(3)
    for N in (4, 6, 8):
        v = rng.normal(size=2 ** N)
        import itertools
        if N == 4:                                    # definition over all orders of the players
            ref = np.zeros(N)
            for p in itertools.permutations(range(N)):
                S = 0
                for i in p:
                    T = S | 1 << (N - 1 - i)
                    ref[i] += v[T] - v[S]
                    S = T
            assert np.allclose(ref / math.factorial(N), shapley(v, N))
        assert np.isclose(shapley(v, N).sum(), v[-1] - v[0])
        assert np.allclose(tt_svd(v, ranks_at(2 ** N, N)), v)
        std, err, ephi, top, r0, rs, deg1, sparse = one(v, N, rng)
        a = rng.normal(size=N)
        add = np.array([sum(a[i] for i in range(N) if S >> (N - 1 - i) & 1) for S in range(2 ** N)])
        assert one(add, N, rng)[6][0] < 1e-9 and np.allclose(shapley(add, N), a)
        assert all(e <= s + 1e-12 for e, s in zip(err, std)) and min(rs) >= 1
    print("selftest passed")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        selftest()
        sys.exit()
    Z = np.load(sys.argv[1], allow_pickle=False)
    ids, V = Z["ids"], Z["V"].astype(np.float64)
    i, n = (int(x) for x in sys.argv[3].split("/")) if len(sys.argv) > 3 else (0, 1)
    ids, V = ids[i::n], V[i::n]
    N = int(round(math.log2(V.shape[1])))
    R = [one(v, N, np.random.default_rng([20261226, N, i, g])) for g, v in enumerate(V)]
    std, err, ephi, top, r0, rs, deg1, sparse = (np.array(x) for x in zip(*R))
    np.savez_compressed(sys.argv[2], ids=ids, std=std, err=err, shap=ephi, top=top, r0=r0, rsign=rs, deg1=deg1, sparse=sparse,
                        dof=np.array([tt_dof(np.array(ranks_at(q, N))) for q in RANKS]))
    print(sys.argv[2], len(ids), float((err - std).max()))
