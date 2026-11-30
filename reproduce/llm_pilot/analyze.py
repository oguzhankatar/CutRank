# -*- coding: utf-8 -*-
"""Cut-rank, cross-cut share and Renyi profiles of measured LLM value tensors.

For every tensor (one sentence, N = 12 word players, coalition index in binary order with player 1 as the most
significant bit) and every contiguous cut k = 1..N-1 of the natural word order:
  * mean-zeroed unfolding, normalized squared singular values lambda_j^2,
  * eps-rank r_eps = min{r : sum_{j>r} sigma_j^2 <= eps * ||V||_F^2} for eps in EPS,
  * gamma_k (cross-cut Fourier share), S^(1/2), S^(1), S^(2), S^(inf),
  * checks of Theorem 4 (S2 <= ln 2 - 2 ln(1 - gamma)), Theorem 5(i) and Theorem 3 (thresholded Fourier ranks).
Also: Fourier energy by interaction order |T|, the effect of random player orders, and a negation/plain comparison.

usage: python analyze.py values_qwen3_8b.npz [values_olmo2_7b.npz ...] --out results.json
       python analyze.py --selftest
"""
import argparse
import json
import math
import os
import sys

import numpy as np
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = (1e-2, 1e-3)
ALPHAS = (0.5, 1.0, 2.0, math.inf)
N_PERM = 50
H1 = np.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)


def fourier(V, N):
    """Orthonormal Walsh-Hadamard transform of a length-2^N vector (binary order)."""
    F = V.reshape((2,) * N).copy()
    for ax in range(N):
        F = np.moveaxis(np.tensordot(H1, F, axes=([1], [ax])), 0, ax)
    return F.reshape(-1)


def renyi(lam2, alpha):
    lam2 = lam2[lam2 > 0]
    if alpha == 1.0:
        return float(-np.sum(lam2 * np.log(lam2)))
    if math.isinf(alpha):
        return float(-math.log(lam2.max()))
    return float(math.log(np.sum(lam2 ** alpha)) / (1.0 - alpha))


def phi(alpha, g, n):
    gn = min(g, 1.0 - 2.0 / n)
    if n == 2:
        return math.log(2.0)
    if alpha == 1.0:
        h = -(gn * math.log(gn) if gn > 0 else 0.0) - ((1 - gn) * math.log(1 - gn) if gn < 1 else 0.0)
        return (1 - gn) * math.log(2) + h + (gn * math.log(n - 2) if gn > 0 else 0.0)
    if math.isinf(alpha):
        return math.log(2) - math.log(1 - gn)
    return math.log(2 ** (1 - alpha) * (1 - gn) ** alpha + (n - 2) ** (1 - alpha) * gn ** alpha) / (1 - alpha)


def eps_rank(s2, eps):
    tot = s2.sum()
    tail = tot - np.cumsum(s2)                     # tail[r-1] = sum_{j>r}
    ok = np.nonzero(tail <= eps * tot)[0]
    return int(ok[0] + 1) if ok.size else len(s2)


def cut_profile(V, N, order=None):
    """Per-cut quantities of one value tensor along an order of the players (default natural)."""
    T = V.reshape((2,) * N)
    if order is not None:
        T = np.transpose(T, order)
    Vb = T.reshape(-1) - T.mean()
    Fb = fourier(Vb, N)
    rows = []
    for k in range(1, N):
        M = Vb.reshape(2 ** k, 2 ** (N - k))
        Fm = Fb.reshape(2 ** k, 2 ** (N - k))
        s = np.linalg.svd(M, compute_uv=False)
        s2 = s ** 2
        lam2 = s2 / s2.sum()
        tot = np.sum(Fm ** 2)
        gamma = float(np.sum(Fm[1:, 1:] ** 2) / tot)
        n = 2 ** min(k, N - k)
        r = {"k": k, "gamma": gamma, "lam2_top2": float(lam2[:2].sum())}
        for e in EPS:
            r[f"r_{e:g}"] = eps_rank(s2, e)
        for a in ALPHAS:
            r[f"S_{a:g}"] = renyi(lam2, a)
            r[f"Phi_{a:g}"] = phi(a, gamma, n)
        r["thm4_bound"] = math.log(2) - 2 * math.log(1 - gamma) if gamma < 1 else math.inf
        r["thm4_ok"] = bool(r["S_2"] <= r["thm4_bound"] + 1e-9)
        r["thm5_ok"] = bool(all(r[f"S_{a:g}"] <= r[f"Phi_{a:g}"] + 1e-9 for a in ALPHAS))
        # Theorem 3 on thresholds tau = c * sigma_1
        sF = np.linalg.svd(Fm[1:, 1:], compute_uv=False)
        ok3 = True
        for c in (0.3, 0.1, 0.03, 0.01):
            tau = c * s[0]
            rv, rc = int(np.sum(s > tau)), int(np.sum(sF > tau))
            ok3 &= (rv - 2 <= rc <= rv)
        r["thm3_ok"] = bool(ok3)
        rows.append(r)
    return rows


def degree_spectrum(V, N):
    Fb = fourier(V - V.mean(), N) ** 2
    deg = np.array([bin(i).count("1") for i in range(2 ** N)])
    e = np.array([Fb[deg == d].sum() for d in range(N + 1)])
    return (e / e.sum()).tolist()


def analyze_file(path):
    d = np.load(path, allow_pickle=True)
    V, noise = d["V"], d["noise"]
    meta = json.load(open(os.path.splitext(path)[0] + ".json", encoding="utf-8"))
    # random player orders: one fixed stream per model, independent of the order of the input files
    rng = np.random.default_rng([12] + list(meta["model"].encode()))
    N = int(round(math.log2(V.shape[1])))
    out = {"model": meta["model"], "N": N, "tensors": []}
    for i, v in enumerate(V):
        sinfo = meta["sentences"][i]
        var = float(np.var(v))
        eta = float(np.mean(np.asarray(noise[i], dtype=float) ** 2) / var) if var > 0 else 0.0
        prof = cut_profile(v, N)
        perm = []
        for _ in range(N_PERM):
            pp = cut_profile(v, N, order=list(rng.permutation(N)))
            perm.append({"max_r1e-2": max(r["r_0.01"] for r in pp), "max_S2": max(r["S_2"] for r in pp),
                         "mean_gamma": float(np.mean([r["gamma"] for r in pp]))})
        out["tensors"].append({"idx": sinfo["idx"], "split": sinfo["split"], "group": sinfo["group"],
                               "v_full": sinfo["v_full"], "eta": eta, "profile": prof,
                               "degree": degree_spectrum(v, N), "perm": perm})
    return out


def summarize(res):
    T = res["tensors"]
    mid = res["N"] // 2
    allr = [r for t in T for r in t["profile"]]
    sm = {"n_tensors": len(T), "n_cuts": len(allr),
          "thm4_viol": sum(not r["thm4_ok"] for r in allr), "thm5_viol": sum(not r["thm5_ok"] for r in allr),
          "thm3_viol": sum(not r["thm3_ok"] for r in allr),
          "eta_max": max(t["eta"] for t in T), "eta_med": float(np.median([t["eta"] for t in T])),
          "S2_over_bound_max": max(r["S_2"] / r["thm4_bound"] for r in allr),
          "S2_over_bound_med": float(np.median([r["S_2"] / r["thm4_bound"] for r in allr]))}
    for g in ("neg", "plain", "all"):
        sel = [t for t in T if g == "all" or t["group"] == g]
        sm[g] = {
            "gamma_mid_med": float(np.median([t["profile"][mid - 1]["gamma"] for t in sel])),
            "S2_mid_med": float(np.median([t["profile"][mid - 1]["S_2"] for t in sel])),
            "r2_mid_med": float(np.median([t["profile"][mid - 1]["r_0.01"] for t in sel])),
            "r3_mid_med": float(np.median([t["profile"][mid - 1]["r_0.001"] for t in sel])),
            "r2_max_med": float(np.median([max(r["r_0.01"] for r in t["profile"]) for t in sel])),
            "deg1_med": float(np.median([t["degree"][1] for t in sel])),
            "deg_le2_med": float(np.median([t["degree"][1] + t["degree"][2] for t in sel])),
            "deg_ge3_med": float(np.median([sum(t["degree"][3:]) for t in sel])),
        }
    neg = [t for t in T if t["group"] == "neg"]
    pla = [t for t in T if t["group"] == "plain"]
    for key, f in (("gamma_mid", lambda t: t["profile"][mid - 1]["gamma"]),
                   ("S2_mid", lambda t: t["profile"][mid - 1]["S_2"]),
                   ("deg_ge3", lambda t: sum(t["degree"][3:]))):
        sm[f"mwu_{key}_p"] = float(mannwhitneyu([f(t) for t in neg], [f(t) for t in pla]).pvalue)
    nat = [max(r["r_0.01"] for r in t["profile"]) for t in T]
    rnd = [float(np.mean([p["max_r1e-2"] for p in t["perm"]])) for t in T]
    sm["order_nat_maxr_med"] = float(np.median(nat))
    sm["order_rand_maxr_med"] = float(np.median(rnd))
    sm["order_frac_nat_le_rand"] = float(np.mean([a <= b for a, b in zip(nat, rnd)]))
    sm["order_nat_maxS2_med"] = float(np.median([max(r["S_2"] for r in t["profile"]) for t in T]))
    sm["order_rand_maxS2_med"] = float(np.median([np.mean([p["max_S2"] for p in t["perm"]]) for t in T]))
    return sm


def selftest():
    """Known games: additive (chi = 2, gamma = 0), multiplicative, pairwise path, random dense."""
    N = 12
    rng = np.random.default_rng(5)
    X = np.array([[int(b) for b in format(i, f"0{N}b")] for i in range(2 ** N)], dtype=float)
    w = rng.uniform(0.5, 2, N)
    add = X @ w
    prof = cut_profile(add, N)
    assert all(abs(r["gamma"]) < 1e-12 and r["r_0.001"] <= 2 for r in prof), "additive"
    a = rng.uniform(0.5, 1.5, N)
    mul = np.prod(np.where(X == 1, a, 1.0), axis=1) - 1
    assert all(r["r_0.001"] <= 2 and r["thm4_ok"] and r["thm5_ok"] for r in cut_profile(mul, N)), "multiplicative"
    pw = sum(rng.uniform(0.5, 2) * X[:, i] * X[:, i + 1] for i in range(N - 1))
    assert all(r["r_0.001"] <= 3 for r in cut_profile(pw, N)), "path, natural order"
    oe = list(range(0, N, 2)) + list(range(1, N, 2))
    assert cut_profile(pw, N, order=oe)[N // 2 - 1]["r_0.001"] >= N // 2, "path, odd/even order"
    dense = rng.standard_normal(2 ** N)
    pr = cut_profile(dense, N)
    assert all(r["thm4_ok"] and r["thm5_ok"] and r["thm3_ok"] for r in pr), "dense"
    assert abs(sum(degree_spectrum(add, N)[2:])) < 1e-12 and abs(degree_spectrum(add, N)[1] - 1) < 1e-12
    # Fourier transform is orthonormal and matches the explicit Kronecker matrix for N = 4
    Hk = np.ones((1, 1))
    for _ in range(4):
        Hk = np.kron(Hk, H1)
    z = rng.standard_normal(16)
    assert np.allclose(fourier(z, 4), Hk @ z)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--out", default=os.path.join(HERE, "results.json"))
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    allres = []
    for f in a.files:
        res = analyze_file(f)
        res["summary"] = summarize(res)
        allres.append(res)
        print(res["model"], json.dumps(res["summary"], indent=1))
    json.dump(allres, open(a.out, "w", encoding="utf-8"), indent=1)
    bad = sum(r["summary"]["thm4_viol"] + r["summary"]["thm5_viol"] + r["summary"]["thm3_viol"] for r in allres)
    print("TOTAL THEOREM VIOLATIONS:", bad)
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
