"""Find a player order that makes the tensor train of a game small.

The game below is a sum of pairwise interactions along a hidden chain. Under a random labelling of the
players the TT is large; ``optimize_order`` recovers an order whose bonds never exceed three.
"""
import numpy as np

import cutrank as cr
from cutrank import games

rng = np.random.default_rng(7)
n = 14
W = np.zeros((n, n))
for i in range(n - 1):
    W[i, i + 1] = W[i + 1, i] = rng.uniform(0.5, 2.0)
chain = games.pairwise(W, a=rng.standard_normal(n))

hidden = rng.permutation(n)
V = np.transpose(chain, hidden)

res = cr.optimize_order(V, eps=None)
print("bond dimensions, given order :", res.natural_ranks, f"({res.natural_params} parameters)")
print("bond dimensions, found order :", res.ranks, f"({res.params} parameters)")
print(f"found order: {list(res.order)}   ({res.gain:.1f}x fewer parameters, {res.evaluations} cuts evaluated)")

tt = cr.tt_svd(V, res.order)
print("exact TT in the found order, max error:", float(np.max(np.abs(tt.full() - V))))
