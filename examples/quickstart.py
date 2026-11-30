"""Cut ranks of a few classical games, and why sparsity and low rank are different structures."""
import numpy as np

import cutrank as cr
from cutrank import games

n = 10
left = list(range(5))

examples = {
    "unanimity u_{2,3,7}": games.unanimity(n, [2, 3, 7]),
    "multiplicative": games.multiplicative([3, 0, 2, 2, 3, 0, -1, 2, 4, 5]),
    "majority": games.majority(n),
    "glove (L | R)": games.glove(n, left),
    "random, degree <= 3": games.random_game(n, degree=3, integer=True, rng=0),
}

print(f"{'game':<22}{'nonzero dividends':>18}{'rank C':>8}{'chi':>5}   chi in [rank C, rank C + 2]")
for name, V in examples.items():
    c = cr.analyze_cut(V, left)
    nnz = np.count_nonzero(cr.dividends(V))
    print(f"{name:<22}{nnz:>18}{c.rank_cross:>8}{c.chi:>5}   {c.bounds}")

print("\ngeneric cut rank of degree-k games at |L| = |R| = 5 (kappa_k, rho_k):")
for k in range(1, 6):
    print(f"  k = {k}: {cr.degree_k_cut_rank(5, 5, k)}")

V = games.random_game(n, degree=3, rng=1)
print("\nentanglement along the natural order of a random degree-3 game:")
print(cr.format_profile(cr.cut_profile(V)))
