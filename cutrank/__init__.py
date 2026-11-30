"""CutRank: cut ranks, Schmidt spectra and tensor-train structure of coalitional value tensors.

    import cutrank as cr
    from cutrank import games

    V = games.majority(12)                      # any array of shape (2,) * n, v(S) at x_i = 1[i in S]
    cr.analyze_cut(V, [0, 1, 2, 3, 4, 5])       # chi and rank C, with rank C <= chi <= rank C + 2
    cr.cut_profile(V)                           # eps-rank, cross-cut share and Renyi entropies per cut
    cr.optimize_order(V)                        # player order with a small tensor train
"""
from ._tensor import as_tensor, coalition_index, coalition_of, from_function, unfold
from .entropy import (cross_cut_share, interaction_spectrum, max_renyi_entropy, renyi, renyi2_bound,
                      renyi_entropy, schmidt_spectrum)
from .rank import (CutRank, analyze_cut, cross_cut_dividends, cross_cut_fourier, cut_rank, eps_rank,
                   rank_mod_p, shapley_interaction_rank)
from .report import cut_profile, format_profile
from .support import degree_k_cut_rank, generic_cut_rank, kappa, rho
from .transforms import (banzhaf_interaction, dividends, dividends_from_shapley_interaction,
                         fourier_coefficients, mean_zero, shapley_interaction, values_from_dividends, walsh)
from .tt import (TensorTrain, optimize_order, random_order_ranks, rank_profile, tt_parameter_bounds,
                 tt_parameters, tt_svd)
from . import games

__version__ = "1.0.0"

__all__ = [
    "as_tensor", "coalition_index", "coalition_of", "from_function", "unfold",
    "dividends", "values_from_dividends", "walsh", "fourier_coefficients", "mean_zero",
    "banzhaf_interaction", "shapley_interaction", "dividends_from_shapley_interaction",
    "cut_rank", "analyze_cut", "CutRank", "cross_cut_dividends", "cross_cut_fourier", "eps_rank", "rank_mod_p",
    "shapley_interaction_rank",
    "schmidt_spectrum", "renyi", "renyi_entropy", "cross_cut_share", "renyi2_bound", "max_renyi_entropy",
    "interaction_spectrum",
    "kappa", "rho", "degree_k_cut_rank", "generic_cut_rank",
    "TensorTrain", "tt_svd", "rank_profile", "tt_parameters", "tt_parameter_bounds", "optimize_order",
    "random_order_ranks",
    "cut_profile", "format_profile", "games",
]
