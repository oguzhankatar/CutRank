"""Numerical verification for
"Cut Rank of Coalitional Value Tensors Counts Cross-Cut Harsanyi Interactions".

Only synthetic, randomly generated set functions are used (no model, no data).
Requires numpy and scipy only.  Usage:

    python verify.py            # full run
    python verify.py --quick    # smaller run for a smoke test
    python verify.py --strict   # every comparison slack set to zero

Conventions (identical to the paper):
  * player i <-> tensor axis i; x_i = 1 <=> i in S; flat index in C order,
    so the coalition mask of a flat index has player i at bit N-1-i;
  * Z = [[1,0],[1,1]] acts on every axis:  V = (Z x ... x Z) D;
  * H = [[1,1],[1,-1]]/sqrt(2) acts on every axis:  F = (H x ... x H) V;
  * unfolding over a cut L|R: axes L first (rows), axes R (columns);
    row/column index 0 is the empty set, so C = D_(L|R)[1:, 1:].
"""
import argparse
import itertools
import math
import sys
import time

import numpy as np
from scipy.linalg import svdvals

PHI = (1.0 + math.sqrt(5.0)) / 2.0
LN2 = math.log(2.0)
P_MOD = 1_000_000_007          # prime for exact rank over GF(p)
REL = 1e-9                     # relative slack for floating comparisons (Moebius basis, entropy)
REL_F = 1e-7                   # relative slack for the Fourier-basis thresholds
SL = 1.0                       # multiplier of every slack; set to 0 by --strict
TAU_FLOOR = 1e-10              # thresholds below TAU_FLOOR * sigma_1 are not tested:
                               # float SVD resolves singular values only to ~eps*sigma_1


# ---------------------------------------------------------------- transforms
def _axis_op(T, N, f):
    out = np.array(T, dtype=float if T.dtype.kind == "f" else T.dtype, copy=True)
    flat = out.reshape(-1)
    for ax in range(N):
        a, b = 2 ** ax, 2 ** (N - ax - 1)
        X = flat.reshape(a, 2, b)
        f(X)
    return out


def zeta(D, N):
    """V = Z^{(x)N} D  (v(S) = sum_{T subset S} d_T)."""
    def f(X):
        X[:, 1, :] += X[:, 0, :]
    return _axis_op(D, N, f)


def moebius(V, N):
    """D = Z^{-(x)N} V  (Harsanyi dividends)."""
    def f(X):
        X[:, 1, :] -= X[:, 0, :]
    return _axis_op(V, N, f)


def wht(V, N):
    """F = Hhat^{(x)N} V with the orthonormal 2x2 Hadamard matrix."""
    out = np.array(V, dtype=float, copy=True)
    flat = out.reshape(-1)
    s = 1.0 / math.sqrt(2.0)
    for ax in range(N):
        X = flat.reshape(2 ** ax, 2, 2 ** (N - ax - 1))
        a = X[:, 0, :].copy()
        b = X[:, 1, :].copy()
        X[:, 0, :] = (a + b) * s
        X[:, 1, :] = (a - b) * s
    return out


def unfold(T, L, R):
    return np.transpose(T, list(L) + list(R)).reshape(2 ** len(L), 2 ** len(R))


def fold(M, L, R):
    perm = list(L) + list(R)
    N = len(perm)
    return np.transpose(M.reshape([2] * N), np.argsort(perm))


# ---------------------------------------------------------------- ranks
def rank_mod(A, p=P_MOD):
    """Exact rank over GF(p) of an integer matrix (vectorised Gauss)."""
    A = np.mod(np.asarray(A, dtype=np.int64), p)
    n, m = A.shape
    r = 0
    for c in range(m):
        if r == n:
            break
        nz = np.nonzero(A[r:, c])[0]
        if nz.size == 0:
            continue
        k = r + nz[0]
        if k != r:
            A[[r, k]] = A[[k, r]]
        inv = pow(int(A[r, c]), p - 2, p)
        A[r] = (A[r] * inv) % p
        f = A[:, c].copy()
        f[r] = 0
        A = (A - (np.outer(f, A[r]) % p)) % p
        r += 1
    return r


def rank_float(A, ref=None):
    """numerical rank with numpy's default tolerance; for a submatrix, `ref` is
    the spectral norm of the full matrix it was cut from (absolute scale)."""
    s = svdvals(A) if A.size else np.zeros(0)
    if s.size == 0 or s[0] == 0:
        return 0
    scale = s[0] if ref is None else max(ref, s[0])
    tol = 4 * max(A.shape) * np.finfo(float).eps * scale
    return int(np.sum(s > tol))


def rank_tau(s, tau):
    return int(np.sum(s > tau))


def eps_rank(s, eps, nrm2):
    """smallest k with sum_{j>k} s_j^2 <= eps * nrm2."""
    tails = np.concatenate([np.cumsum((s ** 2)[::-1])[::-1], [0.0]])
    return int(np.argmax(tails <= eps * nrm2))


def pad(s, n):
    out = np.zeros(n)
    out[: s.size] = s
    return out


# ---------------------------------------------------------------- degree-k bounds (Prop. 1)
def _binsum(n, lo, hi):
    return sum(math.comb(n, j) for j in range(lo, hi + 1))


def rho_k(a, b, k):
    """exact generic rank of C for dividends of degree <= k (Proposition 1)."""
    return min(_binsum(a, 1, t - 1) + _binsum(b, 1, k - t) for t in range(1, k + 1))


def kappa_k(a, b, k):
    """exact generic cut rank chi for dividends of degree <= k (Proposition 1)."""
    return min(_binsum(a, 0, t - 1) + _binsum(b, 0, k - t) for t in range(0, k + 2))


def grouped_k(a, b, k):
    """row-group bound min(sum_j min(C(a,j), sum_{i<=k-j} C(b,i)), same with a, b swapped)."""
    bl = sum(min(math.comb(a, j), _binsum(b, 1, k - j)) for j in range(1, k))
    br = sum(min(math.comb(b, j), _binsum(a, 1, k - j)) for j in range(1, k))
    return min(bl, br)


def rowcount_k(a, b, k):
    """the bound of the first version: min(sum_{j<k} C(a,j), sum_{j<k} C(b,j))."""
    return min(_binsum(a, 1, k - 1), _binsum(b, 1, k - 1))


# ---------------------------------------------------------------- Renyi entropies (Thm. 5)
ALPHAS = (0.5, 1.0, 1.5, 2.0, 3.0, math.inf)


def renyi(mu, al):
    """Renyi entropy of order al of the probability vector mu (natural log)."""
    mu = mu[mu > 0]
    if al == 1.0:
        return float(-np.sum(mu * np.log(mu)))
    if al == math.inf:
        return float(-math.log(mu.max()))
    return float(math.log(np.sum(mu ** al)) / (1.0 - al))


def phi_bound(g, n, al):
    """Phi_alpha(gamma; n) of Theorem 5 (with gamma replaced by min(gamma, 1 - 2/n))."""
    gn = min(g, 1.0 - 2.0 / n)
    if al == math.inf:
        return min(LN2 - math.log(1.0 - gn), math.log(n))
    if al == 1.0:
        h = (-gn * math.log(gn) if gn > 0 else 0.0) - ((1 - gn) * math.log(1 - gn) if gn < 1 else 0.0)
        return (1 - gn) * LN2 + h + (gn * math.log(n - 2) if n > 2 else 0.0)
    tail = (n - 2) ** (1 - al) * gn ** al if n > 2 else 0.0
    return math.log(2 ** (1 - al) * (1 - gn) ** al + tail) / (1 - al)


def nfree_bound(g, al):
    """ln 2 - alpha/(alpha-1) ln(1-gamma) for alpha > 1 (alpha = inf: ln 2 - ln(1-gamma))."""
    c = 1.0 if al == math.inf else al / (al - 1.0)
    return LN2 - c * math.log(1.0 - g)


# ---------------------------------------------------------------- families
def random_cut(rng, N):
    k = int(rng.integers(1, N))
    if rng.random() < 0.5:
        L = list(range(k))
    else:
        L = sorted(rng.choice(N, size=k, replace=False).tolist())
    R = [i for i in range(N) if i not in L]
    return L, R


def mask_to_tuple(mask, N):
    return tuple((mask >> (N - 1 - i)) & 1 for i in range(N))


def popcounts(N):
    return np.array([bin(m).count("1") for m in range(2 ** N)])


def make_game(fam, rng, N, L, R):
    """Return (D, V, is_integer, info) with D the dividend tensor."""
    shape = (2,) * N
    pc = popcounts(N).reshape(shape)
    info = {}
    if fam == "dense_int":
        D = rng.integers(-3, 4, size=shape).astype(np.int64)
    elif fam == "sparse_int":
        s = int(rng.integers(1, 2 * N + 1))
        D = np.zeros(2 ** N, dtype=np.int64)
        idx = rng.choice(np.arange(1, 2 ** N), size=s, replace=False)
        D[idx] = rng.choice([-3, -2, -1, 1, 2, 3], size=s)
        D = D.reshape(shape)
    elif fam == "pairwise_int":
        D = rng.integers(-3, 4, size=shape).astype(np.int64)
        D[pc > 2] = 0
    elif fam == "separable_int":
        D = rng.integers(-3, 4, size=shape).astype(np.int64)
        M = unfold(D, L, R)
        M[1:, 1:] = 0
        D = np.ascontiguousarray(fold(M, L, R))
    elif fam == "lowrank_int":
        r = int(rng.integers(0, 6))
        nl, nr = 2 ** len(L), 2 ** len(R)
        M = np.zeros((nl, nr), dtype=np.int64)
        for _ in range(r):
            u = rng.integers(-2, 3, size=nl - 1)
            w = rng.integers(-2, 3, size=nr - 1)
            M[1:, 1:] += np.outer(u, w)
        M[0, :] = rng.integers(-3, 4, size=nr)
        M[:, 0] = rng.integers(-3, 4, size=nl)
        D = np.ascontiguousarray(fold(M, L, R))
        info["r"] = r
    elif fam == "multiplicative_int":
        a = rng.choice([-2, -1, 0, 2, 3], size=N)
        D = np.ones(2 ** N, dtype=np.int64)
        for m in range(2 ** N):
            x = mask_to_tuple(m, N)
            for i in range(N):
                if x[i]:
                    D[m] *= int(a[i]) - 1
        D[0] = 0
        D = D.reshape(shape)
    elif fam == "unanimity":
        t = int(rng.integers(1, N + 1))
        T = sorted(rng.choice(N, size=t, replace=False).tolist())
        idx = [0] * N
        for i in T:
            idx[i] = 1
        D = np.zeros(shape, dtype=np.int64)
        D[tuple(idx)] = 1
        info["T"] = T
    elif fam == "dense_gauss":
        D = rng.standard_normal(shape)
    elif fam == "decay":
        rho = float(rng.choice([0.2, 0.35, 0.5]))
        D = rng.standard_normal(shape) * rho ** pc
    elif fam == "lowrank_noisy":
        r = int(rng.integers(0, 6))
        nl, nr = 2 ** len(L), 2 ** len(R)
        M = np.zeros((nl, nr))
        for _ in range(r):
            M[1:, 1:] += np.outer(rng.standard_normal(nl - 1), rng.standard_normal(nr - 1))
        M[0, :] = rng.standard_normal(nr)
        M[:, 0] = rng.standard_normal(nl)
        M += 10.0 ** (-rng.uniform(2, 8)) * rng.standard_normal((nl, nr))
        D = np.ascontiguousarray(fold(M, L, R))
    elif fam == "multiplicative_float":
        a = rng.uniform(0.2, 3.0, size=N)
        a[np.abs(a - 1) < 0.1] += 0.3
        V = np.ones(2 ** N)
        for m in range(2 ** N):
            x = mask_to_tuple(m, N)
            V[m] = np.prod([a[i] for i in range(N) if x[i]]) - 1.0
        V = V.reshape(shape)
        return moebius(V, N), V, False, info
    elif fam == "sparse_float":
        s = int(rng.integers(1, 2 * N + 1))
        D = np.zeros(2 ** N)
        idx = rng.choice(np.arange(1, 2 ** N), size=s, replace=False)
        D[idx] = rng.standard_normal(s) * 10.0 ** rng.uniform(-3, 1, size=s)
        D = D.reshape(shape)
    else:
        raise ValueError(fam)
    integer = D.dtype.kind == "i"
    V = zeta(D, N)
    return D, V, integer, info


INT_FAMS = ["dense_int", "sparse_int", "pairwise_int", "separable_int",
            "lowrank_int", "multiplicative_int", "unanimity"]
FLT_FAMS = ["dense_gauss", "decay", "lowrank_noisy", "multiplicative_float",
            "sparse_float"]


# ---------------------------------------------------------------- Banzhaf
def banzhaf_bruteforce(vflat, N):
    """I_B(T) = 2^{-(N-|T|)} sum_{S subset N\\T} sum_{W subset T}(-1)^{|T|-|W|} v(S u W)."""
    full = 2 ** N - 1
    out = np.zeros(2 ** N)
    for T in range(2 ** N):
        t = bin(T).count("1")
        comp = full ^ T
        tot = 0.0
        S = comp
        while True:
            W = T
            while True:
                tot += (-1) ** (t - bin(W).count("1")) * vflat[S | W]
                if W == 0:
                    break
                W = (W - 1) & T
            if S == 0:
                break
            S = (S - 1) & comp
        out[T] = tot / 2 ** (N - t)
    return out


def banzhaf_from_dividends(dflat, N):
    """I_B(T) = sum_{U superset T} 2^{-(|U|-|T|)} d_U (Grabisch et al. 2000)."""
    pc = popcounts(N)
    out = np.zeros(2 ** N)
    for T in range(2 ** N):
        U = np.arange(2 ** N)
        sel = (U & T) == T
        out[T] = np.sum(dflat[sel] * 2.0 ** (-(pc[sel] - pc[T])))
    return out


def sii_bruteforce(vflat, N):
    """Shapley interaction index (Grabisch-Roubens 1999):
    I(T) = sum_{S subset N\T} (N-|S|-|T|)! |S|! / (N-|T|+1)! * Delta_T v(S)."""
    full = 2 ** N - 1
    pc = popcounts(N)
    out = np.zeros(2 ** N)
    for T in range(2 ** N):
        t = pc[T]
        comp = full ^ T
        tot, S = 0.0, comp
        while True:
            s = pc[S]
            wgt = math.factorial(N - s - t) * math.factorial(s) / math.factorial(N - t + 1)
            dlt, W = 0.0, T
            while True:
                dlt += (-1) ** (t - pc[W]) * vflat[S | W]
                if W == 0:
                    break
                W = (W - 1) & T
            tot += wgt * dlt
            if S == 0:
                break
            S = (S - 1) & comp
        out[T] = tot
    return out


def sii_from_dividends(dflat, N):
    """I(T) = sum_{U superset T} d_U / (|U| - |T| + 1) (Grabisch et al. 2000)."""
    pc = popcounts(N)
    out = np.zeros(2 ** N)
    U = np.arange(2 ** N)
    for T in range(2 ** N):
        sel = (U & T) == T
        out[T] = np.sum(dflat[sel] / (pc[sel] - pc[T] + 1))
    return out


def bernoulli_fracs(m):
    """Bernoulli numbers B_0..B_m as exact fractions, with B_1 = -1/2."""
    from fractions import Fraction
    B = [Fraction(1)]
    for n in range(1, m + 1):
        B.append(-sum(math.comb(n + 1, k) * B[k] for k in range(n)) / (n + 1))
    return B


def det_fraction(M):
    """Exact determinant of a square matrix of fractions (Gaussian elimination)."""
    M = [row[:] for row in M]
    n, det = len(M), 1
    for c in range(n):
        p = next((r for r in range(c, n) if M[r][c] != 0), None)
        if p is None:
            return 0
        if p != c:
            M[c], M[p] = M[p], M[c]
            det = -det
        det *= M[c][c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            if f:
                M[r] = [a - f * b for a, b in zip(M[r], M[c])]
    return det


def dividends_from_sii(Iflat, N, B):
    """d_T = sum_{U superset T} B_{|U|-|T|} I(U) (Grabisch et al. 2000), B_1 = -1/2."""
    pc = popcounts(N)
    out = np.zeros(2 ** N)
    U = np.arange(2 ** N)
    Bf = np.array([float(b) for b in B])
    for T in range(2 ** N):
        sel = (U & T) == T
        out[T] = np.sum(Bf[pc[sel] - pc[T]] * Iflat[sel])
    return out


def game_from(N, fn, dtype=np.int64):
    """value tensor V[x] = fn(x) for x in {0,1}^N (C order, player 0 first)."""
    vals = [fn(x) for x in itertools.product((0, 1), repeat=N)]
    return np.array(vals, dtype=dtype).reshape((2,) * N)


def chi_rC(V, L, R, integer):
    """(chi, rank C) of the cut L|R; exact over GF(p) for integer tensors."""
    N = V.ndim
    D = moebius(V, N)
    Dm, Vm = unfold(D, L, R), unfold(V, L, R)
    Cm = Dm[1:, 1:]
    if integer:
        return rank_mod(Vm), rank_mod(Cm)
    return rank_float(Vm.astype(float)), rank_float(Cm.astype(float),
                                                     ref=np.linalg.norm(Dm.astype(float), 2))


def max_matching(adj):
    """size of a maximum matching of a bipartite graph given by a boolean biadjacency matrix."""
    nl, nr = adj.shape
    match_r = [-1] * nr

    def augment(u, seen):
        for w in range(nr):
            if adj[u, w] and not seen[w]:
                seen[w] = True
                if match_r[w] < 0 or augment(match_r[w], seen):
                    match_r[w] = u
                    return True
        return False
    return sum(int(augment(u, [False] * nr)) for u in range(nl))


def tt_svd(V, tol=1e-11):
    """TT-SVD in the natural player order: returns (ranks r_1..r_{N-1}, relative error)."""
    N = V.ndim
    Cc = np.asarray(V, dtype=float).reshape(1, -1)
    cores, ranks, rp = [], [], 1
    for k in range(N - 1):
        Cc = Cc.reshape(rp * 2, -1)
        U, s, Vt = np.linalg.svd(Cc, full_matrices=False)
        r = max(int(np.sum(s > tol * s[0])) if s.size and s[0] > 0 else 1, 1)
        cores.append(U[:, :r].reshape(rp, 2, r))
        Cc = s[:r, None] * Vt[:r]
        ranks.append(r)
        rp = r
    cores.append(Cc.reshape(rp, 2, 1))
    out = cores[0]
    for G in cores[1:]:
        out = np.tensordot(out, G, axes=([out.ndim - 1], [0]))
    out = out.reshape(V.shape)
    err = float(np.linalg.norm(out - V) / max(np.linalg.norm(V), 1e-300))
    return ranks, err


def tt_params(prof):
    """parameter count sum_k 2 r_{k-1} r_k with r_0 = r_N = 1."""
    r = [1] + list(prof) + [1]
    return sum(2 * r[k - 1] * r[k] for k in range(1, len(r)))


def structured_checks(rng, quick):
    """Proposition 1 (degree k), Propositions 2-3 (structured classes), Theorem 5 attainment,
    Remark 2 constants, the SLOCC identities of the state dictionary and the rank profiles of Proposition 4."""
    out = {}
    viol = 0
    Z = np.array([[1.0, 0.0], [1.0, 1.0]])

    def kron_pow(M, m):
        A = np.ones((1, 1))
        for _ in range(m):
            A = np.kron(A, M)
        return A

    # ---- Remark 2: the factor phi^N is attained by D = x y^T (top singular vectors)
    att = 0.0
    for N in range(6, 13):
        a = N // 2
        ZL, ZR = kron_pow(Z, a), kron_pow(Z, N - a)
        x = np.linalg.svd(ZL)[2][0]
        y = np.linalg.svd(ZR)[2][0]
        Dm = np.outer(x, y)
        r = svdvals(ZL @ Dm @ ZR.T)[0] / svdvals(Dm)[0] / PHI ** N
        att = max(att, abs(r - 1.0))
    out["phiN_att"] = att
    viol += int(att > 1e-9)
    restr = {}
    for m in (1, 5, 10):
        A = kron_pow(Z, m)[:, 1:]               # columns of the non-empty subsets
        sA = svdvals(A)
        restr[m] = (float(sA[-1] * PHI ** m), float(sA[0] / PHI ** m))
    out["restr"] = restr

    # ---- Proposition 1: degree-k games, exact generic ranks and integer upper bounds
    deg = {"cases": 0, "gen_viol": 0, "int_viol": 0, "int_eq": 0, "order_viol": 0,
           "strict30": 0, "cases30": 0, "first": None}
    nmax = 8 if quick else 12
    for N in range(2, nmax + 1):
        pcm = popcounts(N).reshape((2,) * N)
        for a in range(1, N):
            b = N - a
            L, R = list(range(a)), list(range(a, N))
            for k in range(2, N + 1):
                sup = pcm <= k
                Dg = np.where(sup, rng.standard_normal((2,) * N), 0.0)
                chi_g, rC_g = chi_rC(zeta(Dg, N), L, R, False)
                deg["gen_viol"] += int(chi_g != kappa_k(a, b, k) or rC_g != rho_k(a, b, k))
                Di = np.where(sup, rng.integers(-3, 4, size=(2,) * N), 0).astype(np.int64)
                chi_i, rC_i = chi_rC(zeta(Di, N), L, R, True)
                ok = chi_i <= kappa_k(a, b, k) and rC_i <= rho_k(a, b, k) and chi_i <= rC_i + 2
                deg["int_viol"] += int(not ok)
                deg["int_eq"] += int(chi_i == kappa_k(a, b, k) and rC_i == rho_k(a, b, k))
                deg["cases"] += 1
    for N in range(2, 31):
        for a in range(1, N):
            for k in range(2, N + 1):
                r_, g_, o_ = rho_k(a, N - a, k), grouped_k(a, N - a, k), rowcount_k(a, N - a, k)
                deg["order_viol"] += int(not (r_ <= g_ <= o_))
                deg["cases30"] += 1
                if r_ < g_:
                    deg["strict30"] += 1
                    if deg["first"] is None or (N, a, k) < tuple(deg["first"][:3]):
                        deg["first"] = (N, a, k, r_, g_, o_)
    viol += deg["gen_viol"] + deg["int_viol"] + deg["order_viol"]
    out["deg"] = deg

    # ---- Proposition 2: block-symmetric games v(S) = h(|S cap L|, |S cap R|)
    sym = {"n": 0, "viol": 0, "gen_full": 0, "thr": 0, "thr_viol": 0, "dicke": 0, "dicke_viol": 0,
           "glove": 0, "glove_viol": 0}
    nhi = 9 if quick else 13
    for it in range(30 if quick else 300):
        N = int(rng.integers(6, nhi))
        L, R = random_cut(rng, N)
        gi = rng.integers(-3, 4, size=N + 1)
        Vi = game_from(N, lambda x: int(gi[sum(x)]))
        chi, _ = chi_rC(Vi, L, R, True)
        G = np.array([[gi[s + t] for t in range(len(R) + 1)] for s in range(len(L) + 1)], dtype=np.int64)
        sym["viol"] += int(chi != rank_mod(G) or chi > min(len(L), len(R)) + 1)
        gf = rng.standard_normal(N + 1)
        chi_f, _ = chi_rC(game_from(N, lambda x: float(gf[sum(x)]), float), L, R, False)
        sym["gen_full"] += int(chi_f == min(len(L), len(R)) + 1)
        sym["n"] += 1
    for N in range(6, nhi):
        pc = popcounts(N)
        for q in range(0, N + 1):
            Vq = game_from(N, lambda x: int(sum(x) >= q))
            Vw = game_from(N, lambda x: int(sum(x) == q))
            if q >= 1:                                   # dividends of the threshold game
                d = moebius(Vq, N).reshape(-1)
                pred = np.array([(-1) ** (t - q) * math.comb(t - 1, q - 1) if t >= q else 0 for t in pc])
                sym["thr_viol"] += int(not np.array_equal(d, pred))
            for kc in range(1, N):
                L, R = list(range(kc)), list(range(kc, N))
                chi, _ = chi_rC(Vq, L, R, True)
                sym["thr_viol"] += int(chi != 1 + min(q, N - q, kc, N - kc))
                sym["thr"] += 1
                chi, _ = chi_rC(Vw, L, R, True)
                sym["dicke_viol"] += int(chi != 1 + min(q, N - q, kc, N - kc))
                sym["dicke"] += 1
    for a in range(1, 7):
        for b in range(1, 7):
            N = a + b
            perm = rng.permutation(N)
            Lg, Rg = sorted(perm[:a].tolist()), sorted(perm[a:].tolist())
            Vg = game_from(N, lambda x: min(sum(x[i] for i in Lg), sum(x[i] for i in Rg)))
            chi, _ = chi_rC(Vg, Lg, Rg, True)
            nnz = int(np.count_nonzero(moebius(Vg, N)))
            sym["glove_viol"] += int(chi != min(a, b) or nnz != (2 ** a - 1) * (2 ** b - 1))
            sym["glove"] += 1
    # worked examples: majority game N = 12, q = 7, and glove game a = b = 6
    NM, QM = 12, 7
    Vm_ = game_from(NM, lambda x: int(sum(x) >= QM))
    sym["maj_nnz"] = int(np.count_nonzero(moebius(Vm_, NM)))
    sym["maj_prof"] = [chi_rC(Vm_, list(range(k)), list(range(k, NM)), True)[0] for k in range(1, NM)]
    sym["maj_N"], sym["maj_q"] = NM, QM
    Vg6 = game_from(12, lambda x: min(sum(x[:6]), sum(x[6:])))
    sym["glove6_nnz"] = int(np.count_nonzero(moebius(Vg6, 12)))
    sym["glove6_chi"] = chi_rC(Vg6, list(range(6)), list(range(6, 12)), True)[0]
    viol += sym["viol"] + sym["thr_viol"] + sym["dicke_viol"] + sym["glove_viol"]
    out["sym"] = sym

    # ---- Proposition 3: additive and pairwise games
    add = {"n": 0, "viol": 0}
    for it in range(20 if quick else 200):
        N = int(rng.integers(6, nhi))
        L, R = random_cut(rng, N)
        w = rng.integers(-3, 4, size=N)
        pat = int(rng.integers(0, 4))
        if pat in (1, 3):
            w[L] = 0
        if pat in (2, 3):
            w[R] = 0
        V = game_from(N, lambda x: int(sum(w[i] * x[i] for i in range(N))))
        chi, _ = chi_rC(V, L, R, True)
        exp = 2 if (np.any(w[L]) and np.any(w[R])) else (1 if np.any(w) else 0)
        add["viol"] += int(chi != exp)
        add["n"] += 1
    pw = {"n": 0, "viol": 0, "gen_n": 0, "gen_viol": 0, "chain_n": 0, "chain_viol": 0,
          "gap": [0, 0, 0], "dp": 0}
    kinds = ["er2", "er5", "chain", "star", "complete"]
    for it in range(30 if quick else 300):
        N = int(rng.integers(6, nhi))
        kind = kinds[it % 5]
        if kind == "chain" and it % 2 == 0:
            kc = int(rng.integers(1, N))
            L, R = list(range(kc)), list(range(kc, N))
        else:
            L, R = random_cut(rng, N)
        E = []
        for i in range(N):
            for j in range(i + 1, N):
                if (kind == "er2" and rng.random() < 0.2) or (kind == "er5" and rng.random() < 0.5) or \
                        (kind == "chain" and j == i + 1) or (kind == "star" and i == 0) or kind == "complete":
                    E.append((i, j))
        dp = it % 4 == 0                                 # a_i = 0: graph games (Deng-Papadimitriou)
        ai = rng.integers(-3, 4, size=N) * (0 if dp else 1)
        wi = {e: int(rng.choice([-3, -2, -1, 1, 2, 3])) for e in E}
        V = game_from(N, lambda x: int(sum(ai[i] * x[i] for i in range(N)) +
                                       sum(wv * x[i] * x[j] for (i, j), wv in wi.items())))
        chi, rC = chi_rC(V, L, R, True)
        W = np.zeros((len(L), len(R)), dtype=np.int64)
        for (i, j), wv in wi.items():
            if i in L and j in R:
                W[L.index(i), R.index(j)] = wv
            elif j in L and i in R:
                W[L.index(j), R.index(i)] = wv
        rW = rank_mod(W) if np.any(W) else 0
        pw["viol"] += int(not (rC == rW and rW <= chi <= rW + 2))
        if rW <= chi <= rW + 2:
            pw["gap"][chi - rW] += 1
        pw["n"] += 1
        pw["dp"] += int(dp)
        if kind == "chain" and L == list(range(len(L))):
            pw["chain_n"] += 1
            pw["chain_viol"] += int(chi > 3)
        Wf = np.where(W != 0, rng.standard_normal(W.shape), 0.0)
        nu = max_matching(W != 0)
        pw["gen_viol"] += int((rank_float(Wf) if np.any(Wf) else 0) != nu)
        pw["gen_n"] += 1
    viol += add["viol"] + pw["viol"] + pw["chain_viol"] + pw["gen_viol"]
    out["add"], out["pw"] = add, pw

    # ---- Theorem 5: attainment by the construction of Remark 5(b), through the full pipeline
    att5 = {"checks": 0, "viol": 0, "rows": []}
    for kk in range(2, 7):
        N = 2 * kk
        L, R = list(range(kk)), list(range(kk, N))
        n = 2 ** kk
        for g_t in (0.05, 0.3, 0.6):
            if g_t > 1 - 2 / n + 1e-12:
                continue
            Q = []
            for _ in range(2):
                X = rng.standard_normal((n, n))
                X[:, 0] = 0.0
                X[0, 0] = 1.0
                Q.append(np.linalg.qr(X)[0])
            QL, QR = Q
            e0 = np.eye(n)[0]
            Fm = math.sqrt((1 - g_t) / 2) * (np.outer(QL[:, 1], e0) + np.outer(e0, QR[:, 1]))
            Fm += math.sqrt(g_t / (n - 2)) * QL[:, 2:] @ QR[:, 2:].T
            Vt = wht(fold(Fm, L, R), N)
            Vt = Vt - Vt.mean()
            F0m = unfold(wht(Vt, N), L, R)
            mu = svdvals(F0m) ** 2 / np.sum(F0m ** 2)
            g = float(np.sum(F0m[1:, 1:] ** 2) / np.sum(F0m ** 2))
            row = [kk, g_t, g]
            for al in ALPHAS:
                Sa, Pa = renyi(mu, al), phi_bound(g, n, al)
                att5["checks"] += 1
                bad = abs(Sa - Pa) > 1e-9          # equality for every order, alpha = inf included
                att5["viol"] += int(bad)
                row.append(Sa)
            att5["rows"].append(row)
    viol += att5["viol"]
    out["att5"] = att5

    # ---- Proposition 4 and the state dictionary: rank profiles at N = 8 (natural order), TT parameter counts
    N = 8
    w8 = np.array([1, 2, 3, 1, 2, 3, 1, 2])
    a8 = np.array([2, 3, 0, 2, 3, 0, -1, 2])
    wc = {(i, i + 1): int(rng.choice([-3, -2, -1, 1, 2, 3])) for i in range(N - 1)}
    ac = rng.integers(1, 4, size=N)
    fam8 = [
        ("unanimity", True, game_from(N, lambda x: int(x[1] and x[2] and x[4]))),
        ("additive", True, game_from(N, lambda x: int(np.dot(w8, x)))),
        ("multiplicative", True, game_from(N, lambda x: int(np.prod([a8[i] for i in range(N) if x[i]])) - 1)),
        ("path", True, game_from(N, lambda x: int(np.dot(ac, x) + sum(wv * x[i] * x[j]
                                                                      for (i, j), wv in wc.items())))),
        ("majority", True, game_from(N, lambda x: int(sum(x) >= 4))),
        ("pairwise", False, None),
        ("degree3", False, None),
        ("general", False, None),
    ]
    pc8 = popcounts(N).reshape((2,) * N)
    prof = {"N": N, "families": [], "viol": 0, "w": w8.tolist(), "a": a8.tolist()}
    for key, integer, V in fam8:
        if V is None:
            kdeg = {"pairwise": 2, "degree3": 3, "general": N}[key]
            V = zeta(np.where(pc8 <= kdeg, rng.standard_normal((2,) * N), 0.0), N)
        chis, rCs = [], []
        for kc in range(1, N):
            c, r = chi_rC(V, list(range(kc)), list(range(kc, N)), integer)
            chis.append(int(c))
            rCs.append(int(r))
        ranks, err = tt_svd(V)
        P = tt_params(chis)
        lo = tt_params([max(1, c) for c in rCs])
        up = tt_params([min(c + 2, 2 ** kc, 2 ** (N - kc)) for kc, c in zip(range(1, N), rCs)])
        pred = {"unanimity": [1] * (N - 1), "additive": [2] * (N - 1), "multiplicative": [2] * (N - 1),
                "majority": [1 + min(4, kc, N - kc) for kc in range(1, N)],
                "pairwise": [kappa_k(kc, N - kc, 2) for kc in range(1, N)],
                "degree3": [kappa_k(kc, N - kc, 3) for kc in range(1, N)],
                "general": [2 ** min(kc, N - kc) for kc in range(1, N)]}.get(key)
        bad = (ranks != chis) or err > 1e-10 or not (lo <= P <= up) or \
            (pred is not None and chis != pred) or (pred is None and max(chis) > 3)
        prof["viol"] += int(bad)
        prof["families"].append({"key": key, "chi": chis, "rankC": rCs, "tt_ranks": ranks,
                                 "tt_err": err, "params": P, "lo": lo, "up": up})
    # SLOCC identities of the dictionary (local invertible maps)
    Vadd = game_from(N, lambda x: float(np.dot(w8, x)), float)
    Ma = [np.linalg.inv(Z @ np.diag([1.0, float(wi_)])) for wi_ in w8]
    Wst = np.zeros((2,) * N)
    for i in range(N):
        idx = [0] * N
        idx[i] = 1
        Wst[tuple(idx)] = 1.0
    Vmul = game_from(N, lambda x: float(np.prod([a8[i] for i in range(N) if x[i]])) - 1.0, float)
    Mm = [np.linalg.inv(np.array([[1.0, 1.0], [1.0, float(ai_)]])) for ai_ in a8]
    ghz = np.zeros((2,) * N)
    ghz[(1,) * N] = 1.0
    ghz[(0,) * N] = -1.0

    def local(T, Ms):
        T = np.array(T, dtype=float)
        for ax, M in enumerate(Ms):
            T = np.moveaxis(np.tensordot(M, T, axes=([1], [ax])), 0, ax)
        return T
    prof["slocc_err"] = max(float(np.max(np.abs(local(Vadd, Ma) - Wst))),
                            float(np.max(np.abs(local(Vmul, Mm) - ghz))))
    prof["viol"] += int(prof["slocc_err"] > 1e-9)
    viol += prof["viol"]
    out["prof"] = prof

    # ---- Proposition 6: Shapley interaction index (SII) unfoldings
    sii = {"n": 0, "err": 0.0, "viol": 0, "max_excess": 0, "una_n": 0, "una_viol": 0,
           "conv_viol": 0, "inv_err": 0.0, "sharp_n": 0, "sharp_viol": 0, "hankel_m": 30, "hankel_viol": 0}
    Bfr = bernoulli_fracs(64)
    for it in range(30 if quick else 300):
        N = 5 + it % 4
        L, R = random_cut(rng, N)
        fam = ["unanimity", "multiplicative_int", "pairwise_int", "lowrank_int", "sparse_int",
               "dense_gauss"][it % 6]
        D, V, integer, _ = make_game(fam, rng, N, L, R)
        Isii = sii_from_dividends(D.astype(float).reshape(-1), N)
        if it % 3 == 0:                                   # brute-force definition on a third
            Idef = sii_bruteforce(V.astype(float).reshape(-1), N)
            sii["err"] = max(sii["err"], float(np.max(np.abs(Isii - Idef)) / max(1.0, np.max(np.abs(Idef)))))
        chi = rank_float(unfold(V.astype(float), L, R))
        rI = rank_float(unfold(Isii.reshape((2,) * N), L, R))
        q = (N + 2) // 2                                 # ceil((N+1)/2) Gauss-Legendre nodes
        sii["viol"] += int(rI > (min(len(L), len(R)) + 1) * chi) + int(rI > q * chi)
        sii["conv_viol"] += int(chi > (min(len(L), len(R)) + 1) * rI)     # Proposition 6(iii)
        Dback = dividends_from_sii(Isii, N, Bfr)
        sii["inv_err"] = max(sii["inv_err"], float(np.max(np.abs(Dback - D.astype(float).reshape(-1)))
                                                     / max(1.0, np.max(np.abs(D)))))
        sii["max_excess"] = max(sii["max_excess"], rI - chi)
        sii["n"] += 1
    for N in range(2, 13):                                # sharpness of 6(iii): I = 1[T = [N]], balanced cut
        a = N // 2
        Ie = np.zeros(2 ** N)
        Ie[2 ** N - 1] = 1.0
        De = dividends_from_sii(Ie, N, Bfr)
        chi_e = rank_float(unfold(De.reshape((2,) * N), list(range(a)), list(range(a, N))))
        rI_e = rank_float(unfold(Ie.reshape((2,) * N), list(range(a)), list(range(a, N))))
        sii["sharp_viol"] += int(chi_e != min(a, N - a) + 1 or rI_e != 1)
        sii["sharp_n"] += 1
    for m in range(sii["hankel_m"] + 1):                  # det(B_{s+t})_{0..m}: exact value and closed form
        from fractions import Fraction
        closed = Fraction((-1) ** (m * (m + 1) // 2))
        for k in range(1, m + 1):
            closed *= Fraction(math.factorial(k) ** 6, math.factorial(2 * k) * math.factorial(2 * k + 1))
        dH = det_fraction([[Bfr[s + t] for t in range(m + 1)] for s in range(m + 1)])
        sii["hankel_viol"] += int(dH == 0 or dH != closed)
    for a in range(1, 7):                                 # unanimity u_[N]: rank = min(a, b) + 1 (Hilbert)
        for b in range(1, 7):
            H = np.array([[1.0 / (s + t + 1) for t in range(b + 1)] for s in range(a + 1)])
            N = a + b
            pc = popcounts(N)
            Iu = np.array([1.0 / (N - pc[U] + 1) for U in range(2 ** N)])
            rI = rank_float(unfold(Iu.reshape((2,) * N), list(range(a)), list(range(a, N))))
            sii["una_viol"] += int(rI != min(a, b) + 1 or np.linalg.matrix_rank(H) != min(a, b) + 1)
            sii["una_n"] += 1
    viol += (sii["viol"] + sii["una_viol"] + int(sii["err"] > 1e-12) + sii["conv_viol"] + sii["sharp_viol"]
             + sii["hankel_viol"] + int(sii["inv_err"] > 1e-9))
    out["sii"] = sii
    out["viol"] = viol
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=20261128)
    ap.add_argument("--strict", action="store_true", help="set every comparison slack to zero")
    args = ap.parse_args()
    global SL
    SL = 0.0 if args.strict else 1.0
    rng = np.random.default_rng(args.seed)
    reps = 8 if args.quick else 80
    Ns = list(range(6, 13))
    t0 = time.time()

    fams = INT_FAMS + FLT_FAMS
    stats = {f: {"n": 0, "t1_viol": 0, "t1p_viol": 0, "gap": [0, 0, 0],
                 "fl_agree": 0, "cor_viol": 0, "cor_n": 0} for f in fams}
    t2 = {"checks": 0, "viol_lo": 0, "viol_up": 0, "eq_lo": 0, "eq_up": 0,
          "sv_viol": 0, "exp_max": 0.0, "eps_checks": 0, "eps_viol": 0,
          "eps_nonvac": 0, "inter_viol": 0}
    t3 = {"checks": 0, "viol": 0, "eq_lo": 0, "eq_up": 0, "sv_err": 0.0,
          "exact_viol": 0}
    t4 = {"n": 0, "viol": 0, "max_excess": -np.inf, "ratios": [], "gammas": [],
          "lam_viol": 0, "gamma0_n": 0, "gamma0_maxS": 0.0}
    t5 = {"checks": 0, "viol": 0, "checks_inf": 0, "viol_inf": 0}
    # excess of the intermediate inequalities before any slack (relative to sigma_1), and the
    # number of checks in which it is positive (these are the only failures under --strict)
    exc = {"sandwich": [0, 0.0], "interlace": [0, 0.0], "lambda": [0, 0.0], "banzhaf": [0, 0.0]}

    def note(key, val):
        if val > 0:
            exc[key][0] += 1
            exc[key][1] = max(exc[key][1], float(val))
    n_inst = 0

    for fam in fams:
        for N in Ns:
            for _ in range(reps):
                L, R = random_cut(rng, N)
                D, V, integer, info = make_game(fam, rng, N, L, R)
                n_inst += 1
                st = stats[fam]
                st["n"] += 1
                Dm = unfold(D, L, R)
                Vm = unfold(V, L, R)
                Cm = Dm[1:, 1:]
                # ---------- Theorem 1 (exact) ----------
                rC_f = rank_float(Cm.astype(float), ref=np.linalg.norm(Dm.astype(float), 2))
                chi_f = rank_float(Vm.astype(float))
                if integer:
                    rC, chi = rank_mod(Cm), rank_mod(Vm)
                    st["fl_agree"] += int(rC == rC_f and chi == chi_f)
                else:
                    rC, chi = rC_f, chi_f
                if not (rC <= chi <= rC + 2):
                    st["t1_viol"] += 1
                else:
                    st["gap"][chi - rC] += 1
                # corollaries
                cross_nnz = int(np.count_nonzero(Cm))
                cor_ok = True
                if fam == "separable_int":                       # Cor. 1.1(a)
                    cor_ok = chi <= 2
                elif fam == "pairwise_int":                      # Cor. 1.1(b) and Prop. 1 with k = 2
                    cor_ok = rC <= rho_k(len(L), len(R), 2) and chi <= kappa_k(len(L), len(R), 2) \
                        and chi <= 2 + min(len(L), len(R))
                elif fam in ("sparse_int", "sparse_float"):      # Cor. 1.1(c), both parts
                    s_all = int(np.count_nonzero(D))
                    cor_ok = chi <= min(s_all, 2 + cross_nnz)
                elif fam == "unanimity":                         # Cor. 1.1(d)
                    cor_ok = chi == 1
                elif fam in ("multiplicative_int", "multiplicative_float"):   # Cor. 1.1(e)
                    cor_ok = (chi == 2) and (rC == 1) and \
                        (np.count_nonzero(np.abs(D) > 1e-14) == 2 ** N - 1)
                if fam in ("separable_int", "pairwise_int", "sparse_int", "sparse_float",
                           "unanimity", "multiplicative_int", "multiplicative_float"):
                    st["cor_n"] += 1
                    st["cor_viol"] += int(not cor_ok)

                Vf, Df, Cf = Vm.astype(float), Dm.astype(float), Cm.astype(float)
                sV, sD, sC = svdvals(Vf), svdvals(Df), svdvals(Cf)
                # ---------- Theorem 2 (numerical, Moebius basis) ----------
                n = sD.size
                sCp = pad(sC, n)
                lo = PHI ** (-N) * sD * (1 - SL * REL)
                hi = PHI ** N * sD * (1 + SL * REL)
                t2["sv_viol"] += int(np.any(sV < lo - SL * 1e-12 * sV[0]) or
                                     np.any(sV > hi + SL * 1e-12 * sV[0]))
                scale = sV[0] if sV[0] > 0 else 1.0
                ok_int = np.all(sCp <= sD + SL * REL * scale) and \
                    np.all(sD[2:] <= sCp[: n - 2] + SL * REL * scale)
                t2["inter_viol"] += int(not ok_int)
                note("sandwich", max(np.max(PHI ** (-N) * sD - sV), np.max(sV - PHI ** N * sD)) / scale)
                note("interlace", max(np.max(sCp - sD), np.max(sD[2:] - sCp[: n - 2]) if n > 2 else 0.0)
                     / scale)
                pos = sV[sV > 0]
                if pos.size:
                    ratio = sV[: sD.size] / np.maximum(sD, 1e-300)
                    good = (sD > 1e-10 * sD[0])
                    if np.any(good):
                        e = np.max(np.abs(np.log(ratio[good]))) / (N * math.log(PHI))
                        t2["exp_max"] = max(t2["exp_max"], float(e))
                if sC.size and sC[0] > 0:
                    top = max(sC[0], sV[0])
                    floor = TAU_FLOOR * top
                    taus = np.exp(rng.uniform(math.log(floor), math.log(top * PHI ** N * 2), 12))
                    taus = np.concatenate([taus, sC[sC > floor][:6]])  # tau at singular values: boundary case
                    for tau in taus:
                        rc = rank_tau(sC, tau)
                        lo_ = rank_tau(sV, PHI ** N * tau * (1 + SL * REL)) - 2
                        up_ = rank_tau(sV, PHI ** (-N) * tau * (1 - SL * REL))
                        t2["checks"] += 1
                        t2["viol_lo"] += int(lo_ > rc)
                        t2["viol_up"] += int(rc > up_)
                        t2["eq_lo"] += int(lo_ == rc)
                        t2["eq_up"] += int(rc == up_)
                    # eps-rank proposition
                    nV2, nD2 = np.sum(sV ** 2), np.sum(sD ** 2)
                    for eps in (1e-1, 1e-2, 1e-3, 1e-6):
                        rc = eps_rank(sC, eps, nD2)
                        lo_ = eps_rank(sV, min(PHI ** (4 * N) * eps, 1.0) * (1 + SL * REL), nV2) - 2
                        up_ = eps_rank(sV, PHI ** (-4 * N) * eps * (1 - SL * REL), nV2)
                        t2["eps_checks"] += 1
                        t2["eps_viol"] += int(lo_ > rc or rc > up_)
                        t2["eps_nonvac"] += int(lo_ > 0 or up_ < min(Vm.shape))
                # ---------- Theorem 3 (Fourier basis) ----------
                F = wht(V.astype(float), N)
                Fm = unfold(F, L, R)
                sF = svdvals(Fm)
                t3["sv_err"] = max(t3["sv_err"], float(np.max(np.abs(sF - sV)) / max(sV[0], 1e-300)))
                CF = Fm[1:, 1:]
                sCF = svdvals(CF)
                if integer:   # exact-rank statement tested where float rank == GF(p) rank
                    rCF = rank_float(CF, ref=sV[0])
                    t3["exact_viol"] += int(not (rCF <= chi_f <= rCF + 2))
                if sV[0] > 0:
                    taus = np.exp(rng.uniform(math.log(sV[0] * TAU_FLOOR), math.log(sV[0] * 2), 12))
                    taus = np.concatenate([taus, sCF[sCF > TAU_FLOOR * sV[0]][:6]])
                    for tau in taus:
                        rc = rank_tau(sCF, tau)
                        lo_ = rank_tau(sV, tau * (1 + SL * REL_F)) - 2
                        up_ = rank_tau(sV, tau * (1 - SL * REL_F))
                        t3["checks"] += 1
                        t3["viol"] += int(lo_ > rc or rc > up_)
                        t3["eq_lo"] += int(lo_ == rc)
                        t3["eq_up"] += int(rc == up_)
                # ---------- Theorem 4 (Renyi-2 upper bound) ----------
                F0 = F.copy()
                F0.reshape(-1)[0] = 0.0            # mean-zeroed tensor: F_empty = 0
                F0m = unfold(F0, L, R)
                nrm2 = float(np.sum(F0m ** 2))
                if nrm2 > 1e-20 * max(1.0, float(np.sum(Fm ** 2))):
                    lam2 = svdvals(F0m) ** 2 / nrm2
                    S2 = -math.log(float(np.sum(lam2 ** 2)))
                    gamma = float(np.sum(F0m[1:, 1:] ** 2)) / nrm2
                    t4["n"] += 1
                    t4["lam_viol"] += int(lam2[:2].sum() < 1 - gamma - SL * REL)
                    note("lambda", (1 - gamma) - lam2[:2].sum())
                    # Theorem 5 (every Renyi order at fixed gamma), n = 2^min(|L|,|R|)
                    nn = 2 ** min(len(L), len(R))
                    for al in ALPHAS:
                        Sa = renyi(lam2, al)
                        t5["checks"] += 1
                        t5["viol"] += int(Sa > phi_bound(gamma, nn, al) + SL * REL * max(1.0, Sa))
                        if al > 1 and gamma < 1 - 1e-12:
                            t5["checks_inf"] += 1
                            t5["viol_inf"] += int(Sa > nfree_bound(gamma, al) + SL * REL * max(1.0, Sa))
                    if gamma < 1 - 1e-12:
                        bound = LN2 - 2 * math.log(1 - gamma)
                        t4["viol"] += int(S2 > bound + SL * REL)
                        t4["max_excess"] = max(t4["max_excess"], S2 - bound)
                        t4["ratios"].append(S2 / bound)
                        t4["gammas"].append(gamma)
                    if gamma < 1e-20:
                        t4["gamma0_n"] += 1
                        t4["gamma0_maxS"] = max(t4["gamma0_maxS"], S2)

    # ---------- Fourier-Banzhaf identity (brute force, N = 6..8) ----------
    bz = {"n": 0, "max_err_def": 0.0, "max_err_div": 0.0, "rank_viol": 0, "sv_viol": 0,
          "ratio_lo": np.inf, "ratio_hi": 0.0}
    nb = 30 if args.quick else 300
    for k in range(nb):
        N = 6 + (k % 3)
        L, R = random_cut(rng, N)
        fam = ["dense_gauss", "decay", "lowrank_int", "sparse_int", "dense_int"][k % 5]
        D, V, integer, _ = make_game(fam, rng, N, L, R)
        vflat = V.astype(float).reshape(-1)
        IB = banzhaf_bruteforce(vflat, N)
        IBd = banzhaf_from_dividends(D.astype(float).reshape(-1), N)
        F = wht(V.astype(float), N).reshape(-1)
        pc = popcounts(N)
        pred = (-2.0) ** pc * 2.0 ** (-N / 2) * F
        scale = max(1.0, np.max(np.abs(IB)))
        bz["max_err_def"] = max(bz["max_err_def"], float(np.max(np.abs(pred - IB)) / scale))
        bz["max_err_div"] = max(bz["max_err_div"], float(np.max(np.abs(IBd - IB)) / scale))
        IBm = unfold(IB.reshape((2,) * N), L, R)[1:, 1:]
        CF = unfold(F.reshape((2,) * N), L, R)[1:, 1:]
        bz["rank_viol"] += int(rank_float(IBm, ref=np.max(np.abs(IB)) * 2 ** N)
                                != rank_float(CF, ref=np.linalg.norm(F) ))
        # singular-value bounds of Corollary 3.1: 2^{2-N/2} s_k(C^F) <= s_k(B^x) <= 2^{N/2} s_k(C^F)
        sB, sCFb = svdvals(IBm), svdvals(CF)
        tolb = SL * 1e-12 * max(np.linalg.norm(IB), 2 ** (N / 2) * np.linalg.norm(F))
        note("banzhaf", max(np.max(2 ** (2 - N / 2) * sCFb - sB), np.max(sB - 2 ** (N / 2) * sCFb)) /
             max(np.linalg.norm(IB), 2 ** (N / 2) * np.linalg.norm(F)))
        bz["sv_viol"] += int(np.any(sB < 2 ** (2 - N / 2) * sCFb * (1 - SL * REL) - tolb) or
                             np.any(sB > 2 ** (N / 2) * sCFb * (1 + SL * REL) + tolb))
        good = sCFb > 1e-8 * np.linalg.norm(F)
        if np.any(good):
            bz["ratio_lo"] = min(bz["ratio_lo"], float(np.min(sB[good] / sCFb[good])))
            bz["ratio_hi"] = max(bz["ratio_hi"], float(np.max(sB[good] / sCFb[good])))
        bz["n"] += 1

    # ---------- Proposition 7 (unanimity family) ----------
    p5 = []
    p5_viol = 0
    for a in range(1, 7):
        for b in range(1, 7):
            if a + b > 12:
                continue
            N = min(12, a + b + 2)
            perm = rng.permutation(N)
            TL, TR = list(perm[:a]), list(perm[a:a + b])
            rest = list(perm[a + b:])
            L = sorted(TL + rest[: len(rest) // 2])
            R = sorted([i for i in range(N) if i not in L])
            idx = [0] * N
            for i in TL + TR:
                idx[i] = 1
            D = np.zeros((2,) * N)
            D[tuple(idx)] = 1.0
            V = zeta(D, N)
            F = wht(V, N)
            # Fourier support and magnitudes: equal magnitude on subsets of T
            Tmask = sum(1 << (N - 1 - i) for i in TL + TR)
            Ff = F.reshape(-1)
            sub = np.array([(m & Tmask) == m for m in range(2 ** N)])
            mags = np.abs(Ff[sub])
            mag_ok = np.allclose(mags, 2 ** (N / 2) * 2.0 ** (-(a + b)), rtol=1e-10) and \
                np.allclose(Ff[~sub], 0, atol=1e-12)
            F0 = F.copy()
            F0.reshape(-1)[0] = 0.0
            F0m = unfold(F0, L, R)
            nrm2 = float(np.sum(F0m ** 2))
            lam2 = svdvals(F0m) ** 2 / nrm2
            S2 = -math.log(float(np.sum(lam2 ** 2)))
            gamma = float(np.sum(F0m[1:, 1:] ** 2)) / nrm2
            gform = (2 ** a - 1) * (2 ** b - 1) / (2 ** (a + b) - 1)
            sbound = -2 * math.log(1 - 2.0 ** (-(a + b)))
            rk = rank_float(F0m)
            ok = mag_ok and abs(gamma - gform) < 1e-10 and S2 <= sbound + SL * 1e-12 and \
                S2 <= LN2 + SL * 1e-12 and rk <= 2
            p5_viol += int(not ok)
            p5.append((a, b, N, gamma, gform, S2, sbound, rk))

    # ---------- tightness example for Theorem 4 at gamma = 0 ----------
    N = 8
    L, R = list(range(4)), list(range(4, 8))
    D = np.zeros((2,) * N)
    i0 = [0] * N
    i0[0] = 1
    D[tuple(i0)] = 1.0
    i1 = [0] * N
    i1[7] = 1
    D[tuple(i1)] = 1.0
    V = zeta(D, N)
    V = V - V.mean()
    F0m = unfold(wht(V, N), L, R)
    lam2 = svdvals(F0m) ** 2 / np.sum(F0m ** 2)
    S2_tight = -math.log(float(np.sum(lam2 ** 2)))
    g_tight = float(np.sum(F0m[1:, 1:] ** 2) / np.sum(F0m ** 2))

    # ---------- asymptotic tightness of Theorem 4 for gamma > 0 ----------
    # Fourier unfolding F = c e0^T + e0 r^T + sum_j sqrt(gamma/m) u_j w_j^T with
    # ||c||^2 = ||r||^2 = (1-gamma)/2, u_j ⊥ {e0, c}, w_j ⊥ {e0, r}; the game is
    # recovered as V = Hhat^{(x)N} F and pushed through the full pipeline.
    tight = []
    N, k = 12, 6
    L, R = list(range(k)), list(range(k, N))
    n = 2 ** k
    m = n - 2
    for gamma_t in (0.1, 0.3, 0.5, 0.7, 0.9):
        def basis(rng_):
            X = rng_.standard_normal((n, n))
            X[:, 0] = 0.0
            X[0, 0] = 1.0
            Q, _ = np.linalg.qr(X)
            return Q * np.sign(np.diag(Q))[None, :]
        QL, QR = basis(rng), basis(rng)
        c = QL[:, 1] * math.sqrt((1 - gamma_t) / 2)
        r = QR[:, 1] * math.sqrt((1 - gamma_t) / 2)
        Fm = np.outer(c, np.eye(n)[0]) + np.outer(np.eye(n)[0], r)
        Fm += math.sqrt(gamma_t / m) * QL[:, 2:] @ QR[:, 2:].T
        Vt = wht(fold(Fm, L, R), N)                 # Hhat is an involution
        Vt = Vt - Vt.mean()
        F0m = unfold(wht(Vt, N), L, R)
        lam2 = svdvals(F0m) ** 2 / np.sum(F0m ** 2)
        S2 = -math.log(float(np.sum(lam2 ** 2)))
        g = float(np.sum(F0m[1:, 1:] ** 2) / np.sum(F0m ** 2))
        pred = -math.log((1 - gamma_t) ** 2 / 2 + gamma_t ** 2 / m)
        tight.append((gamma_t, g, S2, pred, LN2 - 2 * math.log(1 - g)))
    rr = np.array(t4["ratios"])
    gg = np.array(t4["gammas"])
    max_ratio_pos = float(rr[gg >= 0.05].max()) if np.any(gg >= 0.05) else float("nan")

    ex = structured_checks(np.random.default_rng(args.seed + 1), args.quick)
    ex["exc"] = exc
    el = time.time() - t0
    # ------------------------------------------------------------ report
    print("=" * 78)
    print(f"instances: {n_inst} random games, N in {Ns[0]}..{Ns[-1]}, seed {args.seed}, "
          f"{el:.1f} s")
    print("-" * 78)
    print("Theorem 1 (exact; GF(p) rank for integer families, float rank otherwise)")
    print(f"{'family':22s}{'n':>6s}{'viol':>6s}{'gap0':>7s}{'gap1':>7s}{'gap2':>7s}"
          f"{'cor.viol':>10s}{'GF=float':>10s}")
    tot_v = 0
    for f in fams:
        s = stats[f]
        tot_v += s["t1_viol"] + s["cor_viol"]
        agree = f"{s['fl_agree']}/{s['n']}" if f in INT_FAMS else "-"
        corv = f"{s['cor_viol']}/{s['cor_n']}" if s["cor_n"] else "-"
        print(f"{f:22s}{s['n']:6d}{s['t1_viol']:6d}{s['gap'][0]:7d}{s['gap'][1]:7d}"
              f"{s['gap'][2]:7d}{corv:>10s}{agree:>10s}")
    print("-" * 78)
    print("Theorem 2 (numerical rank, Moebius basis)")
    print(f"  tau-checks {t2['checks']}, lower-bound violations {t2['viol_lo']}, "
          f"upper-bound violations {t2['viol_up']}")
    print(f"  equality in lower bound {t2['eq_lo']/max(t2['checks'],1):.3f}, "
          f"in upper bound {t2['eq_up']/max(t2['checks'],1):.3f}")
    print(f"  singular-value sandwich violations {t2['sv_viol']}, "
          f"interlacing violations {t2['inter_viol']}")
    print(f"  max |log(s_k(V)/s_k(D))| / (N log phi) = {t2['exp_max']:.3f}  (theory <= 1)")
    print(f"  eps-rank checks {t2['eps_checks']}, violations {t2['eps_viol']}, "
          f"non-vacuous {t2['eps_nonvac']}")
    print("-" * 78)
    print("Theorem 3 (Fourier basis)")
    print(f"  max rel. singular-value difference F vs V: {t3['sv_err']:.2e}")
    print(f"  exact-rank violations {t3['exact_viol']}, tau-checks {t3['checks']}, "
          f"violations {t3['viol']}, eq. lower {t3['eq_lo']/max(t3['checks'],1):.3f}, "
          f"eq. upper {t3['eq_up']/max(t3['checks'],1):.3f}")
    print(f"  Fourier-Banzhaf identity on {bz['n']} games (N=6..8): max rel. error "
          f"{bz['max_err_def']:.2e} (definition), dividend formula {bz['max_err_div']:.2e}, "
          f"rank mismatches {bz['rank_viol']}")
    print(f"  Corollary 3.1 singular-value bounds: violations {bz['sv_viol']}, observed ratios "
          f"s_k(B)/s_k(C^F) in [{bz['ratio_lo']:.3f}, {bz['ratio_hi']:.3f}]")
    print("-" * 78)
    r = np.array(t4["ratios"])
    print("Theorem 4 (Renyi-2 upper bound, mean-zeroed tensor)")
    print(f"  games {t4['n']}, violations {t4['viol']}, lambda1^2+lambda2^2 violations "
          f"{t4['lam_viol']}, max(S2 - bound) = {t4['max_excess']:.3e}")
    print(f"  S2/bound: median {np.median(r):.3f}, 90th pct {np.quantile(r, 0.9):.3f}, "
          f"max {r.max():.4f}")
    print(f"  gamma = 0 games {t4['gamma0_n']}, max S2 there {t4['gamma0_maxS']:.4f} (ln 2 = {LN2:.4f})")
    print(f"  random games with gamma >= 0.05: max S2/bound = {max_ratio_pos:.4f}")
    print(f"  tightness example: gamma = {g_tight:.2e}, S2 = {S2_tight:.6f}, bound = {LN2:.6f}")
    print("  near-extremal family (N = 12, |L| = 6, m = 62):")
    print(f"  {'gamma':>8s}{'measured':>10s}{'S2':>10s}{'predicted':>11s}{'bound':>10s}")
    for (gt, g, S2, pred, bd) in tight:
        print(f"  {gt:8.2f}{g:10.6f}{S2:10.6f}{pred:11.6f}{bd:10.6f}")
    tight_viol = sum(int(abs(g - gt) > 1e-9 or abs(S2 - pred) > 1e-9 or S2 > bd + SL * 1e-12)
                     for (gt, g, S2, pred, bd) in tight)
    print(f"  near-extremal family violations {tight_viol}")
    print("-" * 78)
    print("Proposition 7 (unanimity games u_T, |T cap L| = a, |T cap R| = b)")
    print(f"  {len(p5)} (a,b) pairs, violations {p5_viol}")
    print(f"  {'a':>2s}{'b':>3s}{'N':>4s}{'gamma':>10s}{'formula':>10s}{'S2':>10s}"
          f"{'S2 bound':>10s}{'rank':>5s}")
    for (a, b, N, g, gf, S2, sb, rk) in p5:
        if a == b or (a, b) in [(1, 6), (6, 1), (2, 5)]:
            print(f"  {a:2d}{b:3d}{N:4d}{g:10.5f}{gf:10.5f}{S2:10.5f}{sb:10.5f}{rk:5d}")
    print("-" * 78)
    print("Theorem 5 (every Renyi order at fixed gamma)")
    print(f"  alphas {ALPHAS}: {t5['checks']} checks against Phi_alpha(gamma; 2^min(|L|,|R|)), "
          f"violations {t5['viol']}; {t5['checks_inf']} checks of the n-free bound, violations {t5['viol_inf']}")
    a5 = ex["att5"]
    print(f"  attainment through the full pipeline: {a5['checks']} checks, violations {a5['viol']}")
    print(f"  {'k':>3s}{'gamma':>7s}" + "".join(f"{'S_' + str(a):>9s}" for a in ALPHAS))
    for row in a5["rows"]:
        print(f"  {row[0]:3d}{row[1]:7.2f}" + "".join(f"{v:9.4f}" for v in row[3:]))
    print("-" * 78)
    dg = ex["deg"]
    print("Proposition 1 (degree-k games, exact generic ranks)")
    print(f"  (|L|,|R|,k) cases with N <= 12: {dg['cases']}; generic (Gaussian) mismatches {dg['gen_viol']}; "
          f"integer GF(p) violations {dg['int_viol']}, equality in {dg['int_eq']}")
    print(f"  N <= 30: {dg['cases30']} cases, order rho <= grouped <= row-count violated {dg['order_viol']}, "
          f"rho < grouped in {dg['strict30']}; first (N,|L|,k,rho,grouped,rowcount) = {dg['first']}")
    sy = ex["sym"]
    print("Proposition 2 (block-symmetric games)")
    print(f"  random symmetric games {sy['n']}: violations {sy['viol']}, generic full rank {sy['gen_full']}/{sy['n']}")
    print(f"  threshold cuts {sy['thr']}: violations {sy['thr_viol']}; exactly-w (Dicke) cuts {sy['dicke']}: "
          f"violations {sy['dicke_viol']}; glove games {sy['glove']}: violations {sy['glove_viol']}")
    print(f"  majority N={sy['maj_N']}, q={sy['maj_q']}: nonzero dividends {sy['maj_nnz']} of {2 ** sy['maj_N']}, "
          f"profile {sy['maj_prof']}; glove 6|6: nonzero dividends {sy['glove6_nnz']}, chi {sy['glove6_chi']}")
    ad, pw = ex["add"], ex["pw"]
    print("Proposition 3 (additive and pairwise games)")
    print(f"  additive {ad['n']}: violations {ad['viol']}; pairwise {pw['n']} (graph games {pw['dp']}): "
          f"violations {pw['viol']}, gap chi - rank W = 0/1/2: {pw['gap']}")
    print(f"  path graphs at contiguous cuts {pw['chain_n']}: chi > 3 in {pw['chain_viol']}; generic rank W = "
          f"matching number: mismatches {pw['gen_viol']}/{pw['gen_n']}")
    pr = ex["prof"]
    print(f"Dictionary and TT profiles (N = {pr['N']}, natural order): violations {pr['viol']}, "
          f"SLOCC identities max error {pr['slocc_err']:.1e}")
    for fm in pr["families"]:
        print(f"  {fm['key']:15s} chi {fm['chi']}  rank C {fm['rankC']}  params {fm['params']} "
              f"in [{fm['lo']}, {fm['up']}]  TT err {fm['tt_err']:.1e}")
    si = ex["sii"]
    print(f"Proposition 6 (SII unfoldings): {si['n']} games, dividend formula vs definition {si['err']:.1e}, "
          f"rank > (min(|L|,|R|)+1) chi or > ceil((N+1)/2) chi in {si['viol']}, max(rank_SII - chi) = {si['max_excess']}; "
          f"unanimity Hilbert ranks {si['una_n']}, violations {si['una_viol']}; converse chi <= (min+1) rank_SII "
          f"violations {si['conv_viol']}, Bernoulli inverse error {si['inv_err']:.1e}; sharpness N = 2..12: "
          f"{si['sharp_viol']}/{si['sharp_n']} failures; Bernoulli Hankel det m <= {si['hankel_m']} vs closed form: "
          f"{si['hankel_viol']} mismatches")
    print("Intermediate inequalities before slack (count with positive excess, max relative excess): " +
          ", ".join(f"{k} {v[0]} / {v[1]:.1e}" for k, v in exc.items()))
    rs = ex["restr"]
    print(f"Remark 2: phi^N attained to {ex['phiN_att']:.1e}; restricted factors (m: phi^m s_min, s_max/phi^m) "
          + ", ".join(f"{m}: {v[0]:.3f}, {v[1]:.3f}" for m, v in rs.items()))
    tot_v += t2["viol_lo"] + t2["viol_up"] + t2["sv_viol"] + t2["inter_viol"] + \
        t2["eps_viol"] + t3["viol"] + t3["exact_viol"] + bz["rank_viol"] + bz["sv_viol"] + \
        t4["viol"] + t4["lam_viol"] + p5_viol + tight_viol + t5["viol"] + t5["viol_inf"] + ex["viol"]
    print("=" * 78)
    print(f"TOTAL VIOLATIONS: {tot_v}")
    if args.strict:
        print("(strict mode: every slack set to zero)")
    return 0 if tot_v == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
