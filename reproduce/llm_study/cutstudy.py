# -*- coding: utf-8 -*-
"""Cut ranks, cross-cut shares and tensor-train sizes of exact value tables over player orders (see PROTOCOL.md).

Player 1 is the most significant bit of the coalition index. A set of players is a bit mask with player i (0-based) at
bit N-1-i, the same convention, so that Fourier coefficient T sits at index mask(T).
usage: python cutstudy.py --selftest
       python cutstudy.py VALUES.npz OUT.npz
"""
import math
import sys

import numpy as np

EPS = (1e-1, 1e-2)
RANKS = (2, 4, 8, 16)
N_RANDOM = {12: 200, 16: 50}
N_NULL = 20
DELTA = (1e-2, 5e-2)                                 # total relative squared error of the TT
N_RANDOM_EQ = {12: 20, 16: 10}                       # random orders in the comparison at equal total error
N_QUERY = 512
SLACK = 1e-9


def fourier(V, N):
    """Orthonormal Walsh-Hadamard transform along the last axis."""
    a = np.array(V, dtype=np.float64)
    lead = a.shape[:-1]
    for ax in range(N):
        a = a.reshape(lead + (2 ** ax, 2, -1))
        a = np.concatenate([a[..., :1, :] + a[..., 1:, :], a[..., :1, :] - a[..., 1:, :]], axis=-2) / math.sqrt(2)
    return a.reshape(lead + (-1,))


def positions(players, N):
    """Coalition indices of the subsets of `players`, first player most significant."""
    out = np.zeros(1, dtype=np.int64)
    for p in players:
        out = np.concatenate([out[:, None], out[:, None] + (1 << (N - 1 - p))], axis=1).reshape(-1)
    return out


def unfold_index(left, right, N):
    return positions(left, N)[:, None] + positions(right, N)[None, :]


def members(mask, N):
    return [i for i in range(N) if mask >> (N - 1 - i) & 1]


def mask_of(players, N):
    return sum(1 << (N - 1 - p) for p in players)


def eps_rank(s2, eps):
    """s2: (..., r) squared singular values in decreasing order."""
    tail = np.cumsum(s2[..., ::-1], axis=-1)[..., ::-1]
    tail = np.concatenate([tail, np.zeros(tail.shape[:-1] + (1,))], axis=-1)
    ok = tail <= eps * tail[..., :1]
    return np.maximum(np.argmax(ok, axis=-1), 1)


def subset_energy(F2, N):
    """E[..., A] = sum of F2 over nonempty subsets of A."""
    a = np.array(F2, dtype=np.float64)
    a[..., 0] = 0
    lead = a.shape[:-1]
    for ax in range(N):
        a = a.reshape(lead + (2 ** ax, 2, -1))
        a = np.concatenate([a[..., :1, :], a[..., :1, :] + a[..., 1:, :]], axis=-2)
    return a.reshape(lead + (-1,))


def shares(F, N):
    """gamma(L) for every mask L (0 for the empty set and the full set)."""
    E = subset_energy(F ** 2, N)
    full = 2 ** N - 1
    comp = full ^ np.arange(2 ** N)
    g = 1 - (E + E[..., comp]) / E[..., full:full + 1]
    g[..., 0] = g[..., full] = 0
    return np.clip(g, 0, 1)


def pair_energy(W, N):
    """Cut weight of a symmetric N x N weight matrix for every mask."""
    X = ((np.arange(2 ** N)[:, None] >> np.arange(N - 1, -1, -1)) & 1).astype(np.float64)
    return np.einsum("ai,ij,aj->a", X, W, 1 - X, optimize=True)


def best_chain(cost, N):
    """Order that minimises the sum of cost(L_k) over the prefixes L_1, ..., L_{N-1}."""
    full = 2 ** N - 1
    best = np.full(2 ** N, np.inf)
    last = np.full(2 ** N, -1, dtype=np.int64)
    best[0] = 0
    c = np.array(cost, dtype=np.float64)
    c[full] = 0
    size = np.array([bin(m).count("1") for m in range(2 ** N)])
    for k in range(1, N + 1):
        ms = np.nonzero(size == k)[0]
        for i in range(N):
            b = 1 << (N - 1 - i)
            m = ms[(ms & b) > 0]
            v = best[m ^ b] + c[m]
            upd = v < best[m]
            best[m[upd]] = v[upd]
            last[m[upd]] = i
    order, m = [], full
    while m:
        order.append(int(last[m]))
        m ^= 1 << (N - 1 - order[-1])
    return order[::-1]


def best_size(r, N):
    """Order that minimises sum_k 2 r(L_{k-1}) r(L_k) over all orders, and the minimum."""
    full = 2 ** N - 1
    r = np.array(r, dtype=np.float64)
    r[0] = r[full] = 1
    best = np.full(2 ** N, np.inf)
    last = np.full(2 ** N, -1, dtype=np.int64)
    best[0] = 0
    size = np.array([bin(m).count("1") for m in range(2 ** N)])
    for k in range(1, N + 1):
        ms = np.nonzero(size == k)[0]
        for i in range(N):
            b = 1 << (N - 1 - i)
            m = ms[(ms & b) > 0]
            v = best[m ^ b] + 2 * r[m ^ b] * r[m]
            upd = v < best[m]
            best[m[upd]] = v[upd]
            last[m[upd]] = i
    order, m = [], full
    while m:
        order.append(int(last[m]))
        m ^= 1 << (N - 1 - order[-1])
    return order[::-1], float(best[full])


def tt_size(ranks):
    r = [1] + [int(x) for x in ranks] + [1]
    return sum(2 * a * b for a, b in zip(r, r[1:]))


def tt_dof(ranks):
    return tt_size(ranks) - sum(int(x) ** 2 for x in ranks)


def tt_svd_error(T, ranks):
    """Relative squared error of TT-SVD with prescribed ranks for a table with player order = axis order."""
    N = int(round(math.log2(T.size)))
    M, left, tot = T.reshape(1, -1), 1, float(np.sum(T ** 2))
    lost = 0.0
    for k in range(N - 1):
        M = M.reshape(left * 2, -1)
        U, s, Vt = np.linalg.svd(M, full_matrices=False)
        r = min(int(ranks[k]), len(s))
        lost += float(np.sum(s[r:] ** 2))
        M, left = s[:r, None] * Vt[:r], r
    return lost / tot


def rank_path(spec, budget):
    """Rank vectors met when rank units are removed one at a time, cheapest first.

    spec: relative squared singular values per cut. Each step removes the unit with the smallest increase of the
    summed tail energy per saved parameter; the path stops when the summed tail (an upper bound of the TT-SVD error)
    exceeds the budget. Every vector satisfies r_k <= 2 r_{k-1} and r_{k-1} <= 2 r_k, as TT-SVD ranks must."""
    n = len(spec)
    r = np.array([1] + [max(1, int(np.sum(np.cumsum(s[::-1])[::-1] > 1e-4 * budget))) for s in spec] + [1])
    for k in range(1, n + 1):
        r[k] = min(r[k], 2 * r[k - 1])
    for k in range(n, 0, -1):
        r[k] = min(r[k], 2 * r[k + 1])
    tail = sum(float(spec[k][r[k + 1]:].sum()) for k in range(n))
    path = [r[1:-1].copy()]
    while True:
        best, at = np.inf, -1
        for k in range(1, n + 1):
            if r[k] > 1 and r[k + 1] <= 2 * (r[k] - 1) and r[k - 1] <= 2 * (r[k] - 1):
                gain = 2 * (r[k - 1] + r[k + 1]) - 2 * r[k] + 1        # change of the free parameters
                cost = float(spec[k - 1][r[k] - 1]) / max(gain, 0.5)
                if cost < best:
                    best, at = cost, k
        if at < 0:
            break
        tail += float(spec[at - 1][r[at] - 1])
        if tail > budget:
            break
        r[at] -= 1
        path.append(r[1:-1].copy())
    return path


def size_at_error(T, spec, delta):
    """(free parameters, error, ranks) of a TT on the greedy path whose measured TT-SVD error is <= delta."""
    path = rank_path(spec, 4 * delta)
    lo, hi = 0, len(path) - 1                          # path[0] satisfies the bound
    err = {0: tt_svd_error(T, path[0])}
    assert err[0] <= delta
    while lo < hi:
        m = (lo + hi + 1) // 2
        err[m] = tt_svd_error(T, path[m])
        if err[m] <= delta:
            lo = m
        else:
            hi = m - 1
    return tt_dof(path[lo]), err[lo], path[lo]


def pair_fit(v, N, rng):
    """vhat({i,j})^2 up to a common factor from a degree-2 least-squares fit on random coalitions."""
    idx = rng.choice(2 ** N, size=N_QUERY, replace=False)
    x = 1.0 - 2.0 * ((idx[:, None] >> np.arange(N - 1, -1, -1)) & 1)
    i, j = np.triu_indices(N, 1)
    A = np.column_stack([np.ones(len(idx)), x, x[:, i] * x[:, j]])
    c = np.linalg.lstsq(A, v[idx], rcond=None)[0][1 + N:]
    W = np.zeros((N, N))
    W[i, j] = W[j, i] = c ** 2
    return W


def phi2(g, n):
    g = np.minimum(g, 1 - 2 / n)
    tail = 0.0 if n == 2 else g ** 2 / (n - 2)
    return -np.log((1 - g) ** 2 / 2 + tail)


def spectra(F, left, right, N, cross=False):
    M = F[..., unfold_index(left, right, N)]
    if cross:
        M = M[..., 1:, 1:]
    return np.linalg.svd(M, compute_uv=False) ** 2


def analyse(V, N, seed):
    G = len(V)
    full = 2 ** N - 1
    V = V - V.mean(axis=1, keepdims=True)
    F = fourier(V, N)
    F[:, 0] = 0
    tot = np.sum(F ** 2, axis=1)
    gam = shares(F, N)
    deg = np.array([bin(m).count("1") for m in range(2 ** N)])
    out = {"var": tot / 2 ** N, "degree": np.stack([(F[:, deg == d] ** 2).sum(1) / tot for d in range(N + 1)], 1)}
    viol = {"thm3": 0, "thm4": 0, "thm5": 0, "cuts": 0}
    rtab = {}                                             # mask -> (len(EPS), G) ranks

    def check(s2, sc2, g, n):
        """Theorems 3 (four thresholds), 4 and 5 for a stack of games at one cut."""
        sv, sc = np.sqrt(s2), np.sqrt(sc2)
        for c in (0.3, 0.1, 0.03, 0.01):
            a, b = np.sum(sv > c * sv[:, :1], 1), np.sum(sc > c * sv[:, :1], 1)
            viol["thm3"] += int(np.sum((b > a) | (b < a - 2)))
        S2 = -np.log(np.sum((s2 / s2.sum(1, keepdims=True)) ** 2, axis=1))
        with np.errstate(divide="ignore"):
            viol["thm4"] += int(np.sum(S2 > math.log(2) - 2 * np.log(1 - g) + SLACK))
        viol["thm5"] += int(np.sum(S2 > phi2(g, n) + SLACK))
        viol["cuts"] += len(g)

    def cut(mask):
        key = min(mask, full ^ mask)
        if key not in rtab:
            left, right = members(key, N), members(full ^ key, N)
            s2 = spectra(F, left, right, N)
            rtab[key] = np.stack([eps_rank(s2, e) for e in EPS])
            check(s2, spectra(F, left, right, N, cross=True), gam[:, key], 2 ** min(len(left), len(right)))
        return rtab[key]

    def ranks_along(order, g=None):
        """(len(EPS), N-1) ranks of game g, or (len(EPS), G, N-1) for all games."""
        t = np.stack([cut(mask_of(order[:k], N)) for k in range(1, N)], axis=-1)
        return t if g is None else t[:, g]

    if N <= 12:
        for m in range(1, 2 ** (N - 1)):
            cut(m)
    word = list(range(N))
    out["r_word"] = ranks_along(word)
    out["gamma_word"] = np.stack([gam[:, mask_of(word[:k], N)] for k in range(1, N)], 1)
    prof = [spectra(F, word[:k], word[k:], N) for k in range(1, N)]
    out["S2_word"] = np.stack([-np.log(np.sum((s / s.sum(1, keepdims=True)) ** 2, axis=1)) for s in prof], 1)
    rng = np.random.default_rng([seed, 1])
    perms = [list(rng.permutation(N)) for _ in range(N_RANDOM[N])]     # same random orders for every game
    rr = np.stack([ranks_along(p) for p in perms])                     # (perm, eps, G, N-1)
    out["r_random"] = rr.astype(np.int16)
    X = {}
    i, j = np.triu_indices(N, 1)
    pidx = np.array([mask_of([a, b], N) for a, b in zip(i, j)])
    qr = np.random.default_rng([seed, 2])
    orders = {k: np.zeros((G, N), int) for k in ("pair", "pair512", "share", "best")}
    if N > 12:
        del orders["best"]
    for g in range(G):
        W = np.zeros((N, N))
        W[i, j] = W[j, i] = F[g, pidx] ** 2
        orders["pair"][g] = best_chain(pair_energy(W, N), N)
        orders["pair512"][g] = best_chain(pair_energy(pair_fit(V[g], N, qr), N), N)
        orders["share"][g] = best_chain(gam[g], N)
        if N <= 12:
            r = np.ones(2 ** N)
            for m, t in rtab.items():
                r[m] = r[full ^ m] = t[1, g]
            orders["best"][g], X[g] = best_size(r, N)
    if N <= 12:
        out["P_best"] = np.array([X[g] for g in range(G)])
    for name, O in orders.items():
        out["order_" + name] = O
        if N <= 12:
            out["r_" + name] = np.stack([ranks_along(list(O[g]), g) for g in range(G)], 1)
            if name == "best":
                out["r_best"] = out["r_best"][1:]          # optimal for EPS[1] only
        else:
            R = np.zeros((len(EPS), G, N - 1), int)
            for g in range(G):
                for k in range(1, N):
                    le, ri = list(O[g][:k]), list(O[g][k:])
                    s2 = spectra(F[g:g + 1], le, ri, N)
                    check(s2, spectra(F[g:g + 1], le, ri, N, cross=True), gam[g:g + 1, mask_of(le, N)],
                          2 ** min(k, N - k))
                    R[:, g, k - 1] = [eps_rank(s2, e)[0] for e in EPS]
            out["r_" + name] = R
    # certificate against the measured TT-SVD error at ranks min(R, 2^k, 2^(N-k)); cuts with full rank lose nothing
    for name in ("word", "share"):
        meas, cert = np.zeros((G, len(RANKS))), np.zeros((G, len(RANKS)))
        for g in range(G):
            o = word if name == "word" else list(orders[name][g])
            T = np.transpose(V[g].reshape((2,) * N), o).reshape(-1)
            sc = [spectra(F[g:g + 1], o[:k], o[k:], N, cross=True)[0] for k in range(1, N)]
            for a, R in enumerate(RANKS):
                size = [min(2 ** k, 2 ** (N - k)) for k in range(1, N)]
                meas[g, a] = tt_svd_error(T, [min(R, n) for n in size])
                cert[g, a] = sum(x[R - 2:].sum() for x, n in zip(sc, size) if n > R) / tot[g]
        out.update({f"meas_{name}": meas, f"cert_{name}": cert})
    # comparison at equal total error
    eqo = {"word": [word] * G}
    eqo.update({n: [list(o) for o in O] for n, O in orders.items()})
    eqo.update({f"random{b}": [perms[b]] * G for b in range(N_RANDOM_EQ[N])})
    f2 = np.sort(F ** 2, axis=1)[:, ::-1]
    tail = np.concatenate([np.cumsum(f2[:, ::-1], 1)[:, ::-1], np.zeros((G, 1))], 1) / tot[:, None]
    for name, O in eqo.items():
        dof, err, sp = (np.zeros((G, len(DELTA))) for _ in range(3))
        for g in range(G):
            o = O[g]
            T = np.transpose(V[g].reshape((2,) * N), o).reshape(-1)
            spec = [spectra(F[g:g + 1], o[:k], o[k:], N)[0] / tot[g] for k in range(1, N)]
            for a, dl in enumerate(DELTA):
                dof[g, a], err[g, a], _ = size_at_error(T, spec, dl)
                sp[g, a] = int(np.argmax(tail[g] <= err[g, a]))
        out.update({f"dof_{name}": dof, f"toterr_{name}": err, f"sparse_{name}": sp})
    # null: coefficients permuted among coalitions of equal size
    nr = np.random.default_rng([seed, 3])
    rn = np.zeros((N_NULL, len(EPS), G, N - 1), np.int16)
    for b in range(N_NULL):
        Fn = F.copy()
        for d in range(1, N):
            at = np.nonzero(deg == d)[0]
            for g in range(G):
                Fn[g, at] = F[g, nr.permutation(at)]
        for k in range(1, N):
            s2 = spectra(Fn, word[:k], word[k:], N)
            rn[b, :, :, k - 1] = [eps_rank(s2, e) for e in EPS]
    out["r_null"] = rn
    out.update({"viol_" + k: v for k, v in viol.items()})
    return out


def selftest():
    import itertools
    rng = np.random.default_rng(0)
    N = 6
    v = rng.standard_normal(2 ** N)
    H = np.ones((1, 1))
    for _ in range(N):
        H = np.kron(H, np.array([[1, 1], [1, -1]]) / math.sqrt(2))
    F = fourier(v, N)
    assert np.allclose(F, H @ v)
    T = v.reshape((2,) * N)
    g = shares(F[None], N)[0]
    vb = v - v.mean()
    for L in ([0, 2, 5], [1], [3, 4], [0, 1, 2, 3, 4]):
        R = [i for i in range(N) if i not in L]
        M = np.transpose(T, L + R).reshape(2 ** len(L), -1)
        assert np.allclose(v[unfold_index(L, R, N)], M)
        FM = F[unfold_index(L, R, N)]
        assert np.allclose(np.linalg.svd(M, compute_uv=False), np.linalg.svd(FM, compute_uv=False))
        assert abs(g[mask_of(L, N)] - np.sum(FM[1:, 1:] ** 2) / np.sum(vb ** 2)) < 1e-12
        assert members(mask_of(L, N), N) == sorted(L)
    # dynamic programmes against brute force over all 720 orders
    W = rng.random((N, N)); W = W + W.T; np.fill_diagonal(W, 0)
    c = pair_energy(W, N)
    pre = lambda o: [mask_of(o[:k], N) for k in range(1, N)]
    o = best_chain(c, N)
    allo = list(itertools.permutations(range(N)))
    assert abs(sum(c[m] for m in pre(o)) - min(sum(c[m] for m in pre(q)) for q in allo)) < 1e-9
    L = [0, 3]
    assert abs(c[mask_of(L, N)] - sum(W[i, j] for i in L for j in range(N) if j not in L)) < 1e-12
    r = rng.integers(1, 9, 2 ** N).astype(float)
    o, p = best_size(r, N)
    val = lambda q: tt_size([r[m] for m in pre(q)])
    assert p == val(o) == min(val(q) for q in allo)
    # eps-rank, TT-SVD and certificate
    s2 = np.array([[5.0, 3.0, 1.0, 1.0]])
    assert eps_rank(s2, 0.1)[0] == 3 and eps_rank(s2, 0.2)[0] == 2 and eps_rank(s2, 0.0)[0] == 4
    Fb = F.copy(); Fb[0] = 0
    for R in (2, 4):
        e = tt_svd_error(vb, [min(R, 2 ** k, 2 ** (N - k)) for k in range(1, N)])
        s = [np.linalg.svd(Fb[unfold_index(list(range(k)), list(range(k, N)), N)], compute_uv=False) ** 2 for k in range(1, N)]
        cs = [np.linalg.svd(Fb[unfold_index(list(range(k)), list(range(k, N)), N)][1:, 1:], compute_uv=False) ** 2 for k in range(1, N)]
        tot = np.sum(vb ** 2)
        assert max(x[R:].sum() for x in s) / tot - 1e-12 <= e <= sum(x[R:].sum() for x in s) / tot + 1e-12
        assert sum(x[R:].sum() for x in s) <= sum(x[R - 2:].sum() for x in cs) + 1e-12
    assert tt_svd_error(vb, [2 ** min(k, N - k) for k in range(1, N)]) < 1e-20
    # greedy path: ranks feasible, error below delta; a rank-2 game is found exactly; free parameters by Jacobian rank
    sp = [x / tot for x in s]
    for dl in (0.3, 0.05):
        d0, e0, rk = size_at_error(vb, sp, dl)
        assert e0 <= dl and d0 == tt_dof(rk) and abs(tt_svd_error(vb, rk) - e0) < 1e-12
    w1 = np.array([sum(c for i, c in enumerate((1.0, 2.0, -1.0, 0.5, 3.0, 1.5)) if m >> (N - 1 - i) & 1) for m in range(2 ** N)])
    w1 -= w1.mean()
    F1 = fourier(w1, N)
    sp1 = [np.linalg.svd(F1[unfold_index(list(range(k)), list(range(k, N)), N)], compute_uv=False) ** 2 / np.sum(w1 ** 2) for k in range(1, N)]
    assert list(size_at_error(w1, sp1, 1e-6)[2]) == [2] * (N - 1)
    rk = [1, 2, 3, 3, 2, 2, 1]
    G0 = [rng.standard_normal((rk[k], 2, rk[k + 1])) for k in range(N)]
    def full_tensor(cores):
        M = cores[0]
        for Q in cores[1:]:
            M = np.tensordot(M, Q, axes=([M.ndim - 1], [0]))
        return M.reshape(-1)
    J = []
    for k in range(N):
        for e in np.ndindex(G0[k].shape):
            E = np.zeros(G0[k].shape); E[e] = 1
            J.append(full_tensor(G0[:k] + [E] + G0[k + 1:]))
    assert np.linalg.matrix_rank(np.array(J)) == tt_dof(rk[1:-1]), "tt_dof"
    # pair fit recovers a game of degree 2
    N = 12
    X = 1.0 - 2.0 * ((np.arange(2 ** N)[:, None] >> np.arange(N - 1, -1, -1)) & 1)
    A = np.triu(rng.standard_normal((N, N)), 1)
    w = np.einsum("ai,ij,aj->a", X, A, X)
    assert np.allclose(pair_fit(w, N, rng), (A + A.T) ** 2)
    Fw = fourier(w, N) / 2 ** (N / 2)
    assert abs(Fw[mask_of([2, 7], N)] - A[2, 7]) < 1e-12
    print("selftest ok")


if __name__ == "__main__":
    if sys.argv[1] == "--selftest":
        selftest()
    else:
        d = np.load(sys.argv[1], allow_pickle=False)
        V = np.asarray(d["V"], dtype=np.float64)
        N = int(round(math.log2(V.shape[1])))
        if len(sys.argv) > 3:                             # part i of n, for parallel runs
            i, n = map(int, sys.argv[3].split("/"))
            V, d = V[i::n], {"ids": d["ids"][i::n]}
        res = analyse(V, N, seed=20261225 + N)
        np.savez_compressed(sys.argv[2], ids=d["ids"], **res)
        print(sys.argv[1], {k: res[k] for k in res if k.startswith("viol")})
