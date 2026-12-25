<div align="center">

# CutRank

**Cut ranks, Schmidt spectra and tensor-train structure of coalitional value tensors**

[![License: MIT](https://img.shields.io/badge/License-MIT-1D3557.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-1D3557.svg)](https://www.python.org/)
[![NumPy and SciPy](https://img.shields.io/badge/depends-NumPy%20%C2%B7%20SciPy-B8322A.svg)](https://numpy.org/)
[![Tests](https://github.com/oguzhankatar/CutRank/actions/workflows/tests.yml/badge.svg)](https://github.com/oguzhankatar/CutRank/actions/workflows/tests.yml)

[Overview](#overview) · [Results](#results) · [Installation](#installation) · [Quick start](#quick-start) ·
[Language models](#value-tensors-of-language-models) · [Reproducing the paper](#reproducing-the-paper) ·
[Citation](#citation)

</div>

---

Shapley values, Banzhaf values and their interaction indices are computed from a value function on all 2<sup>N</sup>
coalitions of N players. Stored as an order-N tensor, this table can be compressed into a tensor train (TT), the
matrix product state of quantum physics, whose bond dimension at each cut is the rank of the corresponding
unfolding. Tensor-train surrogates make exact attributions tractable when those ranks are small, but nothing told
a user **which interaction structure makes them small**, how to measure it, or in which order to place the
players. CutRank answers these questions with three parts:

1. **Exact cut ranks from interactions.** At every cut L|R the bond dimension χ is fixed, to within two, by the
   rank of the matrix of Harsanyi dividends that cross the cut: rank C ≤ χ ≤ rank C + 2, over every field. Closed
   forms cover games of bounded degree (k-additive games), any prescribed dividend support, and the symmetric,
   threshold, glove, additive, pairwise and multiplicative families.
2. **Entanglement diagnostics with sharp bounds.** For the mean-zeroed tensor, the share γ of variance carried by
   Fourier coefficients that straddle a cut bounds every Rényi entanglement entropy from above, with the exact
   maximum; numerical ranks transfer without loss to the cross-cut Fourier block and the Banzhaf interaction matrix.
3. **Player orders with small tensor trains, and exact LLM value tensors.** A search over player orders that
   reduces the TT size, and a module that measures the full value tensor of a Hugging Face language model on a
   text with its words as players.

## Overview

<p align="center"><img src="assets/overview.png" width="100%" alt="Cut rank and cross-cut dividends"></p>

*(a) The value tensor of a game with six players, its tensor train and the unfolding at the cut L|R; the bond
across the cut is the rank of the unfolding. (b) In the Harsanyi dividend basis the unfolding splits into a
boundary part of rank at most two and the cross-cut dividend matrix C. (c) Three games that reach the three possible
gaps χ − rank C = 0, 1, 2: a unanimity game, a multiplicative game whose 63 dividends are all nonzero but whose cut
rank is two, and a game with pairwise interactions only.*

**Why it matters.** Low cut rank and sparse interactions are different structures. The multiplicative game
v(S) = ∏<sub>i∈S</sub> a<sub>i</sub> − 1 has all 2<sup>N</sup> − 1 dividends nonzero and χ = 2 at every cut;
threshold, majority and glove games are dense with χ ≤ min(|L|, |R|) + 1. Methods that assume a sparse Möbius
or Fourier spectrum and methods that assume a small tensor train therefore address different classes of games, and
CutRank tells which class a value function belongs to.

## Results

<p align="center"><img src="assets/order_search.png" width="100%" alt="Player-order search"></p>

**Player orders.** (a) A game with pairwise interactions along a hidden chain of 14 players, presented in a random
order: the exact tensor train needs bond dimensions up to 7 and 548 parameters. `optimize_order` finds an order
with every bond at most 3 and 212 parameters, from 805 evaluated cuts in about two seconds. (b) Exact value
tensors of six language models on 24 sentiment sentences (12 word players, `examples/data`): the word order of
the sentence is already far better than random orders, and the search improves on it for every model.

| Model | median ε-rank at the middle cut | cross-cut share γ<sub>6</sub> | variance in orders ≥ 3 | TT size: random | word order | searched |
|:--|:--:|:--:|:--:|:--:|:--:|:--:|
| Qwen3-1.7B | 13.5 | 0.25 | 0.27 | 1969 | 1451 | **1394** |
| Qwen3-4B | 12.0 | 0.19 | 0.17 | 1554 | 1162 | **1080** |
| Qwen3-8B | 12.5 | 0.20 | 0.18 | 1671 | 1213 | **1134** |
| OLMo-2-1B-Instruct | 11.5 | 0.14 | 0.14 | 1473 | 1019 | **1010** |
| OLMo-2-7B-Instruct | 16.0 | 0.21 | 0.22 | 2270 | 1722 | **1683** |
| Mistral-7B-Instruct-v0.3 | 17.5 | 0.23 | 0.22 | 2522 | 2052 | **1925** |

Medians over the sentences; ε = 10<sup>-2</sup>; TT sizes are parameter counts of the ε-rank tensor train
(`python examples/llm_sentences.py`). The tensors are not of low rank at fine tolerances, about a fifth of their
variance sits in interactions of order three and higher, and their Rényi-2 entropy stays well below the bound of
the cross-cut share.

<p align="center"><img src="assets/llm_tensors.png" width="92%" alt="Structure of LLM value tensors"></p>

## Installation

```bash
pip install git+https://github.com/oguzhankatar/CutRank.git
```

or, from a clone, `pip install -e .` (add `[llm]` to measure language models, `[dev]` for the tests). The core
needs only NumPy and SciPy. Value tensors are dense, so N up to about 20 players is practical.

## Quick start

**Command line**

```bash
cutrank analyze examples/data/sst2_value_tensors.npz --index 2 5 --order
```

```text
players: 12   coalitions: 4096
eps = 0.01
 cut  r_eps   gamma      S1  S1 max      S2  S2 bound  ratio
------------------------------------------------------------
   1      2   0.268   0.611   0.693   0.544     1.317   0.41
   ...
   6     12   0.340   1.165   2.502   0.746     1.524   0.49
   ...
  11      2   0.075   0.260   0.693   0.145     0.849   0.17

variance share by interaction order |T|:
  1:0.432  2:0.239  3:0.139  4:0.094  5:0.055  6:0.026  7:0.011  8:0.003 ...

TT bond dimensions (eps-ranks): [2, 4, 6, 8, 11, 12, 11, 8, 5, 3, 2]   parameters: 1170
searched order: [11, 10, 8, 9, 6, 7, 0, 1, 5, 3, 4, 2]
bond dimensions: [2, 3, 5, 8, 10, 12, 11, 8, 5, 3, 2]   parameters: 1092   (1.07x smaller)
```

**Python**

```python
import numpy as np
import cutrank as cr
from cutrank import games

V = games.multiplicative([3, 0, 2, 2, 3, 0, -1, 2, 4, 5])   # any array of shape (2,) * N works
np.count_nonzero(cr.dividends(V))                          # 1023: every dividend is nonzero
cr.analyze_cut(V, [0, 1, 2, 3, 4])                         # CutRank(..., chi=2, rank_cross=1, ...)

V = games.majority(12)
cr.rank_profile(V)                                         # [2, 3, 4, 5, 6, 6, 6, 5, 4, 3, 2], exact over GF(p)
cr.tt_parameter_bounds(V)                                  # (424, 284, 632): smallest TT and its bounds

cr.degree_k_cut_rank(6, 6, 3)                              # (14, 12): generic chi and rank C, degree <= 3
cr.generic_cut_rank([(0, 6), (1, 7), (2, 8), (0, 1, 2)], 12, range(6))   # (4, 3) for this support

V = games.random_game(10, degree=3, rng=1)
L = [0, 1, 2, 3, 4]
g = cr.cross_cut_share(V, L)                               # 0.210
cr.renyi_entropy(V, L, 2), cr.renyi2_bound(g)              # 0.883 <= 1.164
cr.renyi_entropy(V, L, 1), cr.max_renyi_entropy(g, 32, 1)  # 1.122 <= 1.775

res = cr.optimize_order(V)                                 # order with a small eps-rank tensor train
tt = cr.tt_svd(V, res.order, rel_eps=1e-3)                 # TT-SVD in that order
```

Values can also come from any function on coalitions: `cr.from_function(lambda S: ..., N)`. Integer-valued games
keep their integer type, and their ranks are computed exactly over GF(p).

## Value tensors of language models

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import cutrank as cr
from cutrank.llm import LLMValueFunction, split_words

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", dtype=torch.float16).cuda().eval()
vf = LLMValueFunction(model, tok, positive=["positive"], negative=["negative"],
                      template_kwargs={"enable_thinking": False})

text = split_words("the plot is thin but the acting never lets you down")
V, noise = vf.value_tensor(text, noise_samples=128)        # 2^10 forward passes, exact up to float noise
print(cr.format_profile(cr.cut_profile(V)))
```

For a coalition S the model sees the text with the words outside S deleted (punctuation is kept), and v(S) is the
log-odds between the two answer sets at the first answer token. Any prompt with a `{text}` field and any pair of
answer word lists can be used. `noise` is the relative noise energy from re-evaluating random coalitions in a
different batch composition. The same is available as `cutrank llm MODEL "text"`.

## API

| Area | Functions |
|:--|:--|
| Transforms | `dividends`, `values_from_dividends`, `walsh`, `fourier_coefficients`, `banzhaf_interaction`, `shapley_interaction`, `dividends_from_shapley_interaction` |
| Cut ranks | `cut_rank`, `analyze_cut`, `cross_cut_dividends`, `cross_cut_fourier`, `eps_rank`, `rank_mod_p`, `shapley_interaction_rank` |
| Generic ranks | `kappa`, `rho`, `degree_k_cut_rank`, `generic_cut_rank` |
| Entropies | `schmidt_spectrum`, `renyi_entropy`, `cross_cut_share`, `renyi2_bound`, `max_renyi_entropy`, `interaction_spectrum`, `cut_profile` |
| Tensor trains | `tt_svd`, `rank_profile`, `tt_parameters`, `tt_parameter_bounds`, `optimize_order`, `random_order_ranks` |
| Games | `games.unanimity`, `additive`, `pairwise`, `multiplicative`, `symmetric`, `threshold`, `majority`, `exactly`, `glove`, `random_game`, `from_dividends`, and the closed-form cut ranks `*_cut_rank` |
| Language models | `llm.LLMValueFunction`, `llm.split_words`, `llm.coalition_texts` |

## Reproducing the paper

[`reproduce/`](reproduce/) holds the code and data of the paper's numerical verification and language-model
pilot.

```bash
cd reproduce
python verify.py               # Theorems 1-5 and Propositions 1-7 on 6,720 random and structured games (~20 s)
```

See [`reproduce/README.md`](reproduce/README.md) for the pilot: sentence selection, measurement, analysis and the
stored value tensors of the six models. [`reproduce/llm_study/`](reproduce/llm_study/) extends the measurements to
the 1,960 value tables of [ExactLLM](https://github.com/oguzhankatar/ExactLLM): nine models, four tasks, 12 and 16
words. Statement numbers in this repository are those of [arXiv:2611.41712](https://arxiv.org/abs/2611.41712).

## Repository layout

```text
cutrank/           the library: transforms, cut ranks, generic ranks, entropies, tensor trains, games, LLM tensors
examples/          short scripts and the value tensors of six language models on 24 sentences
tests/             unit tests of every statement the library relies on
reproduce/         numerical verification, language-model pilot and the study of 1,960 value tables, with stored results
assets/            figures of this page
```

## How it works

Write V for the value tensor and D = (Z<sup>-1</sup>)<sup>⊗N</sup>V for the tensor of Harsanyi dividends, with
Z = [[1, 0], [1, 1]] acting on every player. Because Z is invertible and acts on each player separately, every
unfolding satisfies V<sub>(L|R)</sub> = Z<sup>⊗|L|</sup> D<sub>(L|R)</sub> (Z<sup>⊗|R|</sup>)<sup>T</sup>, so the
cut rank is the rank of the dividend unfolding. Ordering its rows and columns with the empty sub-coalition first,

&nbsp;&nbsp;&nbsp;&nbsp;D<sub>(L|R)</sub> = [[d<sub>∅</sub>, a<sup>T</sup>], [b, C]],

where a and b hold the one-sided dividends and C the dividends of coalitions that meet both sides. The first row
and column add rank at most two, which gives rank C ≤ χ ≤ rank C + 2. If the dividends vanish outside a family of
coalitions, χ is at most the matching number of the bipartite graph of that support and equals it for generic
values; for degree at most k the matching numbers have closed forms κ<sub>k</sub> and ρ<sub>k</sub>.

In the orthonormal Walsh–Hadamard basis the same split holds without conditioning loss, and the cross-cut Fourier
block is a diagonal rescaling of the cross-cut Banzhaf interaction matrix. With γ the squared Frobenius norm of the
cross-cut Fourier block over that of the whole mean-zeroed unfolding, the two largest Schmidt coefficients carry
at least 1 − γ, so S<sup>(2)</sup> ≤ ln 2 − 2 ln(1 − γ); `max_renyi_entropy` gives the exact maximum of every Rényi
order at given γ and cut size. The Shapley interaction index is not a local transform, but it is an integral of
local ones, ∫<sub>0</sub><sup>1</sup> K<sub>x</sub><sup>⊗N</sup>D dx with K<sub>x</sub> = [[1, x], [0, 1]]; its
unfolding rank and χ determine each other up to the factor min(|L|, |R|) + 1.

A tensor train in a given order needs a bond of size χ<sub>k</sub> at each contiguous cut, so the order decides
which cuts must carry the interactions. `optimize_order` builds a greedy order from every starting player, adding
the player that keeps the next cut smallest, and then moves single players while the parameter count
Σ 2 r<sub>k−1</sub> r<sub>k</sub> decreases. The rank of a cut depends only on the set of players on its left, so
ranks are cached and revisited cuts cost nothing.

## Limitations

* Value tensors are dense: memory and time grow as 2<sup>N</sup>, so about 20 players is the practical limit on a
  workstation. For a language model every coalition is one forward pass.
* The order search is a heuristic. It returns the given order if it finds nothing better, but it does not certify
  optimality.
* Numerical ranks in the Möbius basis lose a factor φ<sup>±N</sup> (φ the golden ratio) through the conditioning of
  the transform; the Fourier-basis quantities are lossless.
* The entropy bounds are upper bounds: a large cross-cut share does not force a large entropy.

## Citation

If you use CutRank, please cite the paper ([arXiv:2611.41712](https://arxiv.org/abs/2611.41712)):

```bibtex
@misc{katar2026cutrank,
  title         = {Cut Rank of Coalitional Value Tensors Counts Cross-Cut {Harsanyi} Interactions},
  author        = {Katar, Oguzhan},
  year          = {2026},
  eprint        = {2611.41712},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2611.41712},
  url           = {https://arxiv.org/abs/2611.41712}
}
```

## License

[MIT](LICENSE). The 24 sentences in `examples/data` and `reproduce/llm_pilot` are quoted from the Stanford
Sentiment Treebank (Socher et al., 2013) as distributed in `stanfordnlp/sst2`; the value tensors were computed
from the published Qwen3, OLMo 2 and Mistral weights under their own licenses.

## Contact

Oguzhan Katar, Department of Software Engineering, Faculty of Technology, Firat University, Elazig, Türkiye ·
okatar@firat.edu.tr · [ORCID 0000-0002-5628-3543](https://orcid.org/0000-0002-5628-3543)
