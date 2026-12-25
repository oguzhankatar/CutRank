# Cut ranks of exact LLM value tables: analysis plan (written before the full run)

Data: exact value tables of the ExactLLM benchmark (arXiv:2612.11095), 200 instances (50 each of sst2, cola, trec, snli)
with N = 12 for nine LLMs (1,800 games) and 80 instances with N = 16 (20 per task) for two of them (160 games).
No new model evaluation. Unit of analysis: game; instances are shared by the models, so intervals resample instances.

Every quantity refers to the mean-zeroed table. r_eps(L) = smallest r with tail energy <= eps * total, r >= 1.
Size of a tensor train (TT) along an order: P_eps = sum_k 2 r_{k-1} r_k with r_k = r_eps(first k players), r_0 = r_N = 1.
Primary tolerance eps = 1e-2; secondary eps = 1e-1.
D_delta = free parameters (sum 2 r_{k-1} r_k - sum r_k^2) of a TT whose total relative squared error is <= delta, with the
ranks chosen greedily from the cut spectra and the error measured by TT-SVD; delta = 1e-2 (primary) and 5e-2. D_delta is
the measure for comparing orders, because P_eps fixes the error per cut and not the total error. D_delta is an upper
bound of the smallest possible count.

Orders compared
  word      surface order of the words
  random    mean over uniformly random orders (N = 12: 200, N = 16: 50)
  pair      minimises sum_k sum_{i in L_k, j not in L_k} vhat({i,j})^2 (exact dynamic programme over subsets)
  pair512   same with vhat({i,j}) from a least-squares fit of degree 2 on 512 uniformly random coalitions
  share     minimises sum_k gamma(L_k) (exact dynamic programme over subsets)
  best      (P-optimal; not optimal for D_delta) minimises P_eps at eps = 1e-2 over all N! orders (N = 12 only, exact dynamic programme over subsets)

Questions
  Q1  size of r_eps and gamma at the middle cut and their dependence on model, task and N
  Q2  is the word order better than a random order (median ratio of D_delta to the mean of 20 random
      orders, 10 for N = 16; percentile of P_word among the 200 random orders, 50 under exchangeability)
  Q3  do pair, pair512 and share give smaller TTs than word; the P-optimal order as a reference (median ratios, 95% intervals)
  Q4  is the rank explained by the variance shares of the interaction orders alone (compared with random orders, not
      with the word order): null in which the Fourier
      coefficients are permuted among the coalitions of the same size (20 draws, word-order cuts)
  Q5  how tight is the certificate sum_k eta_{R-2}(C^F_k) / total for the relative squared error of TT-SVD with
      ranks min(R, 2^k, 2^{N-k}), R in {2, 4, 8, 16}, (cuts with min(2^k, 2^{N-k}) > R only) against the
      measured error; share of vacuous certificates (> 1)
  Q6  numbers stored by the TT (gauge freedom removed) against the number of Fourier coefficients that a best sparse
      approximation needs for the same error (positions of the coefficients and the order of the TT not counted)
  Checks  Theorems 3, 4 and 5 on every cut of all orders above except the null; r_eps at the middle cut against the published structure files

All results are reported whichever way they point.

Intervals: bootstrap over instances, stratified by task. Runs are split into 4 parts per model for N = 12 and 8 for
N = 16; the random streams of pair512 and of the null restart in each part.
Known beforehand: the pilot on 24 sentences of the preprint (word order against random orders), the middle-cut ranks and
variance shares in the ExactLLM structure files, and test runs on a handful of games.

Added after the full run (`cutextra.py`): the null that keeps every coefficient and randomises its sign, the standard
TT-SVD bound, and the Shapley values of the truncated tensor train with sparse and additive baselines.
