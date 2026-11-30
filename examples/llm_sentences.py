"""Structure of exact LLM value tensors (bundled data: six models, 24 SST-2 sentences, 12 word players).

For each model: median eps-rank at the middle cut, cross-cut share, how close the Renyi-2 entropy comes to
its bound, the variance share of interactions of order three and higher, and the TT size in the word
order, in a searched order and in random orders.
"""
import json
import pathlib

import numpy as np

import cutrank as cr

here = pathlib.Path(__file__).parent / "data"
with np.load(here / "sst2_value_tensors.npz") as z:
    V_all, models = z["V"], z["models"]
sentences = json.loads((here / "sst2_sentences.json").read_text(encoding="utf-8"))["sentences"]
n = 12
eps = 1e-2

print(f"{'model':<34}{'r_eps(k=6)':>11}{'gamma_6':>9}{'S2/bound':>10}{'|T|>=3':>8}"
      f"{'TT words':>10}{'TT search':>11}{'TT random':>11}")
for m, name in enumerate(models):
    rows = []
    for s in range(len(sentences)):
        V = V_all[m, s].reshape((2,) * n)
        prof = cr.cut_profile(V, eps=eps)
        mid = prof[n // 2 - 1]
        word = cr.tt_parameters([c.eps_rank for c in prof])
        best = cr.optimize_order(V, eps=eps, sweeps=3).params
        rnd = [cr.tt_parameters(cr.rank_profile(V, rng_order, eps=eps, centered=True))
               for rng_order in (np.random.default_rng(s * 10 + j).permutation(n) for j in range(10))]
        rows.append((mid.eps_rank, mid.gamma, max(c.bound_ratio for c in prof),
                     cr.interaction_spectrum(V)[3:].sum(), word, best, np.mean(rnd)))
    r = np.median(np.array(rows), axis=0)
    print(f"{name:<34}{r[0]:>11.1f}{r[1]:>9.2f}{r[2]:>10.2f}{r[3]:>8.2f}{r[4]:>10.0f}{r[5]:>11.0f}{r[6]:>11.0f}")
print("\nmedians over the 24 sentences; TT sizes are parameter counts of eps-rank trains (eps = 1e-2)")
