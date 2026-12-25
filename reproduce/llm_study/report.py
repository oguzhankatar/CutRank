# -*- coding: utf-8 -*-
"""Summaries of the cutstudy outputs: LaTeX macros, table rows and CSV files for the figure.
usage: python report.py RUN_DIR STRUCTURE_DIR EXTRA_DIR"""
import csv, glob, os, re, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RUN, STR = sys.argv[1], sys.argv[2]
MODELS = [("qwen3_1p7b", "Qwen3-1.7B"), ("qwen3_4b", "Qwen3-4B"), ("qwen3_8b", "Qwen3-8B"), ("olmo2_1b", "OLMo-2-1B"),
          ("olmo2_7b", "OLMo-2-7B"), ("mistral_7b", "Mistral-7B"), ("granite33_2b", "Granite-3.3-2B"),
          ("smollm3_3b", "SmolLM3-3B"), ("phi4_mini", "Phi-4-mini")]
TASKS = ["sst2", "cola", "trec", "snli"]
B = 4000


EXTRA = sys.argv[3]


def load(key, n, RUN=RUN):
    parts = sorted(glob.glob(os.path.join(RUN, f"{key}_n{n}_*.npz")))
    Z = [np.load(p, allow_pickle=False) for p in parts]
    ax = {"r_word": 1, "r_pair": 1, "r_pair512": 1, "r_share": 1, "r_best": 1, "r_random": 2, "r_null": 2}
    D = {}
    for k in Z[0].files:
        if k == "dof":
            D[k] = Z[0][k]
        elif k.startswith("viol"):
            D[k] = sum(int(z[k]) for z in Z)
        else:
            D[k] = np.concatenate([z[k] for z in Z], axis=ax.get(k, 0))
    o = np.argsort(D["ids"])
    for k in D:
        if not k.startswith("viol") and k != "dof":
            D[k] = np.take(D[k], o, axis=ax.get(k, 0))
    return D


DATA = {(k, 12): load(k, 12) for k, _ in MODELS}
DATA.update({(k, 16): load(k, 16) for k in ("qwen3_1p7b", "olmo2_1b")})
for (k, n), D in DATA.items():
    E = load(k, n, EXTRA)
    assert (E["ids"] == D["ids"]).all() and np.allclose(E["err"], D["meas_word"], atol=1e-9)
    D.update({"x_" + a: E[a] for a in E})
size = lambda r: (lambda q: np.sum(2 * q[..., :-1] * q[..., 1:], -1))(np.concatenate([np.ones(r.shape[:-1] + (1,)), r, np.ones(r.shape[:-1] + (1,))], -1).astype(float))
for (k, n), D in DATA.items():                       # derived quantities per game
    R = [D[f"dof_random{b}"] for b in range(200) if f"dof_random{b}" in D]
    D["dof_random"] = np.mean(R, axis=0)
    D["task"] = np.array([str(i).split("-")[0] for i in D["ids"]])
    D["rmid"] = D["r_word"][1][:, n // 2 - 1].astype(float)
    D["rmid_rand"] = D["r_random"][:, 1, :, n // 2 - 1].mean(0)
    D["rmid_null"] = D["r_null"][:, 1, :, n // 2 - 1].mean(0)
    P = size(D["r_random"][:, 1])
    pw = size(D["r_word"][1])
    D["pct"] = 100 * (np.mean(P < pw, 0) + 0.5 * np.mean(P == pw, 0))
    D["rsign"] = D["x_rsign"].mean(1)
    if "r_best" in D:
        D["pbest"] = size(D["r_best"][-1]) / pw
    D["span"] = D["gamma_word"].sum(1)
    q = np.arange(n + 1)
    D["span_rand"] = D["degree"] @ ((q - 1.0).clip(0) * (n + 1) / (q + 1))
    f = os.path.join(STR, f"structure_{k}_n{n}.csv")
    S = {r["game"]: float(r["rank_mid"]) for r in csv.DictReader(open(f, encoding="utf-8"))}
    assert all(S[str(i)] == r for i, r in zip(D["ids"], D["rmid"])), ("structure file", k, n)


def pool(field, n, sel=None):
    """(model, instance) matrix; instances are aligned because every model sees the same ones."""
    ks = [k for k, m in DATA if m == n]
    ids = DATA[(ks[0], n)]["ids"]
    assert all((DATA[(k, n)]["ids"] == ids).all() for k in ks)
    X = np.stack([field(DATA[(k, n)]) for k in ks])
    t = DATA[(ks[0], n)]["task"]
    return X, t


def ci(field, n, stat=np.median):
    X, t = pool(field, n)
    rng = np.random.default_rng(7)
    idx = np.concatenate([rng.choice(np.nonzero(t == a)[0], size=(B, (t == a).sum())) for a in TASKS], axis=1)
    b = np.array([stat(X[:, i]) for i in idx])
    return float(stat(X)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


M = {}
def mac(name, val):
    assert re.fullmatch("[A-Za-z]+", name), name
    M[name] = val
f2 = lambda x: f"{x:.2f}"
def rng_(vals, fmt):
    a, b = fmt(min(vals)), fmt(max(vals))
    return a if a == b else f"{a}--{b}"
cif = lambda t, f=f2: f"{f(t[0])} [{f(t[1])}, {f(t[2])}]"
th = lambda x: f"{int(round(x)):,}".replace(",", "{,}")
mac("StudyGames", "1{,}960"); mac("StudyGamesT", "1{,}800"); mac("StudyGamesS", "160")
for t in ("thm3", "thm4", "thm5"):
    mac("StudyViol" + {"3": "Three", "4": "Four", "5": "Five"}[t[-1]], str(sum(D["viol_" + t] for D in DATA.values())))
mac("StudyCuts", f"{sum(D['viol_cuts'] for D in DATA.values()) / 1e6:.1f}")
assert sum(len(D["ids"]) for D in DATA.values()) == 1960
ORD = [("word", "Word"), ("pair", "Pair"), ("pair512", "PairQ"), ("share", "Share"), ("best", "Best")]
for n, N in ((12, "T"), (16, "S")):
    ks = [k for k, m in DATA if m == n]
    med = lambda f: [float(np.median(f(DATA[(k, n)]))) for k in ks]
    mac("Rmid" + N, rng_(med(lambda D: D["rmid"]), lambda x: f"{x:g}"))
    mac("RmidLoose" + N, rng_(med(lambda D: D["r_word"][0][:, n // 2 - 1]), lambda x: f"{x:g}"))
    mac("RmidMax" + N, str(int(max(D["rmid"].max() for (k, m), D in DATA.items() if m == n))))
    mac("Gmid" + N, rng_(med(lambda D: D["gamma_word"][:, n // 2 - 1]), f2))
    mac("High" + N, rng_(med(lambda D: D["degree"][:, 3:].sum(1)), f2))
    mac("Pct" + N, f"{np.median(pool(lambda D: D['pct'], n)[0]):.0f}")
    mac("PctBelow" + N, f"{100 * np.mean(pool(lambda D: D['pct'], n)[0] < 50):.0f}")
    mac("Dword" + N, rng_(med(lambda D: D["dof_word"][:, 0]), th))
    mac("DwordLoose" + N, rng_(med(lambda D: D["dof_word"][:, 1]), th))
    mac("SpanWord" + N, cif(ci(lambda D: D["span"], n))); mac("SpanRand" + N, cif(ci(lambda D: D["span_rand"], n)))
    mac("SpanRatio" + N, cif(ci(lambda D: D["span"] / D["span_rand"], n)))
    for d, dn in ((0, ""), (1, "Loose")):
        for o, on in ORD:
            if o == "best" and n == 16:
                continue
            mac(f"Rnd{on}{dn}{N}", cif(ci(lambda D: D["dof_" + o][:, d] / D["dof_random"][:, d], n)))
            if o != "word":
                mac(f"Wrd{on}{dn}{N}", cif(ci(lambda D: D["dof_" + o][:, d] / D["dof_word"][:, d], n)))
                mac(f"WrdFrac{on}{dn}{N}", f"{100 * np.mean(pool(lambda D: D['dof_' + o][:, d] < D['dof_word'][:, d], n)[0]):.0f}")
        mac(f"RndFracWord{dn}{N}", f"{100 * np.mean(pool(lambda D: D['dof_word'][:, d] < D['dof_random'][:, d], n)[0]):.0f}")
        mac(f"Sparse{dn}{N}", cif(ci(lambda D: D["dof_word"][:, d] / D["sparse_word"][:, d], n)))
        mac(f"SparseFrac{dn}{N}", f"{100 * np.mean(pool(lambda D: D['dof_word'][:, d] < D['sparse_word'][:, d], n)[0]):.0f}")
    mac("NullRand" + N, cif(ci(lambda D: D["rmid_rand"] / D["rmid_null"], n)))
    mac("NullMid" + N, rng_(med(lambda D: D["rmid_null"]), lambda x: f"{x:.1f}"))
    mac("RandMid" + N, rng_(med(lambda D: D["rmid_rand"]), lambda x: f"{x:.1f}"))
    for a, R in enumerate(("Two", "Four", "Eight", "Sixteen")):
        mac(f"Meas{R}{N}", f"{np.median(pool(lambda D: D['meas_word'][:, a], n)[0]):.3f}")
        mac(f"Cert{R}{N}", f"{np.median(pool(lambda D: D['cert_word'][:, a], n)[0]):.3f}")
        mac(f"Vac{R}{N}", f"{100 * np.mean(pool(lambda D: D['cert_word'][:, a], n)[0] > 1):.0f}")
        assert all((D["meas_" + o] <= D["cert_" + o] + 1e-9).all() for D in DATA.values() for o in ("word", "share"))
    mac("SignRatio" + N, cif(ci(lambda D: D["rmid"] / D["rsign"], n)))
    mac("SignBelow" + N, f"{100 * np.mean(pool(lambda D: D['rmid'] < D['rsign'], n)[0]):.0f}")
    for d, dn in ((0, ""), (1, "Loose")):
        mac(f"SparseTwo{dn}{N}", f"{100 * np.mean(pool(lambda D: D['dof_word'][:, d] < 2 * D['sparse_word'][:, d], n)[0]):.0f}")
    mac("SparseBits" + N, f"{100 * np.mean(pool(lambda D: D['dof_word'][:, 0] < (1 + n / 32) * D['sparse_word'][:, 0], n)[0]):.0f}")
    for a, R in enumerate(("Two", "Four", "Eight", "Sixteen")):
        mac(f"Std{R}{N}", f"{np.median(pool(lambda D: D['x_std'][:, a], n)[0]):.3f}")
        mac(f"Shap{R}{N}", f2(np.median(pool(lambda D: D['x_shap'][:, a], n)[0])))
        mac(f"ShapSp{R}{N}", f2(np.median(pool(lambda D: D['x_sparse'][:, a, 0], n)[0])))
        mac(f"Top{R}{N}", f"{100 * np.mean(pool(lambda D: D['x_top'][:, a], n)[0]):.0f}")
    mac("ShapOne" + N, f2(np.median(pool(lambda D: D["x_deg1"][:, 0], n)[0])))
    mac("TopOne" + N, f"{100 * np.mean(pool(lambda D: D['x_deg1'][:, 1], n)[0]):.0f}")
X, t = pool(lambda D: D["pbest"], 12)
mac("PrefMed", f"{np.median(X):.2f}"); mac("PrefTen", f"{np.percentile(X, 10):.2f}")
X, t = pool(lambda D: np.min([D["dof_" + o][:, 0] for o in ("best", "share", "pair", "pair512")], 0) / D["dof_word"][:, 0], 12)
mac("BestOfFour", f"{100 * np.mean(X < 0.95):.0f}")
X, t = pool(lambda D: D["dof_best"][:, 0] / D["dof_word"][:, 0], 12)
mac("RefSnli", f2(np.median(X[:, t == "snli"])))
rows = []
for n in (12, 16):
    for a, R in enumerate((2, 4, 8, 16)):
        g = lambda f, h=lambda x: f"{x:.3f}": h(float(np.median(pool(f, n)[0])))
        pc = lambda f: f"{100 * np.mean(pool(f, n)[0]):.0f}"
        rows.append(" & ".join([str(n), str(R), th(DATA[("qwen3_1p7b", n)]["x_dof"][a]), g(lambda D: D["meas_word"][:, a]), g(lambda D: D["x_std"][:, a]), g(lambda D: D["cert_word"][:, a]),
            g(lambda D: D["x_shap"][:, a]), pc(lambda D: D["x_top"][:, a]), g(lambda D: D["x_sparse"][:, a, 2]), g(lambda D: D["x_sparse"][:, a, 0]), pc(lambda D: D["x_sparse"][:, a, 1])]) + r"\\")
    rows.append(" & ".join([str(n), "--", str(n), "", "", "", "", "", "", "", ""]) + r"\\")
    g1 = lambda i: pool(lambda D: D["x_deg1"][:, i], n)[0]
    rows[-1] = " & ".join([str(n), "add.", str(n)] + ["--"] * 5 + [f"{np.median(pool(lambda D: 1 - D['degree'][:, 1], n)[0]):.3f}", f"{np.median(g1(0)):.3f}", f"{100 * np.mean(g1(1)):.0f}"]) + r"\\"
mac("TableTrunc", "\n".join(rows))
rows = []
for n in (12, 16):
    for k, lab in MODELS:
        if (k, n) not in DATA:
            continue
        D = DATA[(k, n)]; md = lambda x, f=f2: f(float(np.median(x)))
        rows.append(" & ".join([lab + (r", $N=16$" if n == 16 else ""), md(D["rmid"], lambda x: f"{x:g}"), md(D["gamma_word"][:, n // 2 - 1]),
            md(D["degree"][:, 3:].sum(1)), md(D["span"] / D["span_rand"]), md(D["dof_word"][:, 0], th)] +
            [md(D["dof_" + o][:, 0] / D["dof_random"][:, 0]) if "dof_" + o in D else "--" for o, _ in ORD]) + r"\\")
mac("TableStudy", "\n".join(rows))
rows = []
for n in (12, 16):
    for t in TASKS:
        g = lambda f: np.concatenate([f(D)[D["task"] == t] for (k, m), D in DATA.items() if m == n])
        md = lambda f, h=f2: h(float(np.median(g(f))))
        rows.append(" & ".join([f"{n}", {"sst2": "sentiment (SST-2)", "cola": "acceptability (CoLA)", "trec": "question type (TREC)", "snli": "inference (SNLI)"}[t],
            md(lambda D: D["rmid"], lambda x: f"{x:g}"), md(lambda D: D["gamma_word"][:, n // 2 - 1]), md(lambda D: D["degree"][:, 3:].sum(1)),
            md(lambda D: D["span"] / D["span_rand"]), md(lambda D: D["dof_word"][:, 0], th)] +
            [md(lambda D: D["dof_" + o][:, 0] / D["dof_random"][:, 0]) if not (o == "best" and n == 16) else "--" for o, _ in ORD]) + r"\\")
mac("TableTask", "\n".join(rows))
# figure data
out = os.path.join(HERE, "figdata"); os.makedirs(out, exist_ok=True)
def wr(name, head, rows):
    with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
q = lambda x: [float(np.percentile(x, p)) for p in (25, 50, 75)]
wr("profile.csv", ["N", "task", "k", "q1", "med", "q3"], [[n, ti + 1, k + 1] + q(np.concatenate([D["r_word"][1][D["task"] == t, k] for (_, m), D in DATA.items() if m == n]))
    for n in (12, 16) for ti, t in enumerate(TASKS) for k in range(n - 1)])
wr("orders.csv", ["N", "order", "p10", "q1", "med", "q3", "p90"], [[n, oi + 1] + [float(np.percentile(pool(lambda D: D["dof_" + o][:, 0] / D["dof_random"][:, 0], n)[0], p)) for p in (10, 25, 50, 75, 90)]
    for n in (12, 16) for oi, (o, _) in enumerate(ORD) if not (o == "best" and n == 16)])
wr("cert.csv", ["N", "R", "mq1", "mmed", "mq3", "cq1", "cmed", "cq3"], [[n, R] + q(pool(lambda D: D["meas_word"][:, a], n)[0]) + q(pool(lambda D: D["cert_word"][:, a], n)[0]) for n in (12, 16) for a, R in enumerate((2, 4, 8, 16))])
X, t = pool(lambda D: D["span"] / D["span_rand"], 12); Y, _ = pool(lambda D: D["dof_word"][:, 0] / D["dof_random"][:, 0], 12)
wr("span.csv", ["task", "x", "y"], [[TASKS.index(t[j]) + 1, X[i, j], Y[i, j]] for i in range(X.shape[0]) for j in range(X.shape[1])])
from scipy.stats import spearmanr
mac("SpanRho", f2(spearmanr(X.ravel(), Y.ravel()).statistic))
for n, N in ((12, "T"), (16, "S")):
    rho = lambda f, g: f2(spearmanr(pool(f, n)[0].ravel(), pool(g, n)[0].ravel()).statistic)
    mac("SpanRho" + N, rho(lambda D: D["span"] / D["span_rand"], lambda D: D["dof_word"][:, 0] / D["dof_random"][:, 0]))
    mac("SignRho" + N, rho(lambda D: D["rmid"], lambda D: D["rsign"]))
wr("null.csv", ["N", "kind", "q1", "med", "q3"], [[n, i + 1] + q(pool(lambda D: D[f], n)[0]) for n in (12, 16) for i, f in enumerate(("rmid", "rsign", "rmid_rand", "rmid_null"))])
open(os.path.join(HERE, "study_macros.tex"), "w", encoding="utf-8", newline="\n").write("".join("\\newcommand{\\%s}{%s}\n" % kv for kv in M.items()))
for k, v in M.items():
    print(k, "=", v)
