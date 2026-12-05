# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Qsun.Qdata.Classical: complexity metrics of a classical dataset X (n samples x d features)
    Qgeometry     : intrinsic_dim_pca (= intrinsic_dim_from_cov), intrinsic_dim_twonn, kernel_effective_rank,
                    effective_rank, rbf_kernel, spectral_complexity (= sepctral_complex_kernel)
    Qinformation  : differential_entropy, mutual_information, pairwise_mutual_information, total_correlation,
                    higher_order_mutual_information (KSG or MINE), interaction_order
    Qalgorithmic  : compression_ratio, kolmogorov_complex, mdl_autoencoder
    Qtopology     : persistence, topological_complexity, normalized_topological_complexity, betti_numbers
    Qprofile      : complexity_profile (the vector v(D)), rank_normalize, RankNormalizer

Reference: C. Pere, Does data complexity predict quantum advantage? arXiv:2509.16410 (2025)
"""
from Qsun.Qdata.Classical.Qgeometry import (intrinsic_dim_pca, intrinsic_dim_from_cov, intrinsic_dim_twonn, rbf_kernel,
                                            effective_rank, kernel_effective_rank, spectral_complexity,
                                            sepctral_complex_kernel)
from Qsun.Qdata.Classical.Qinformation import (differential_entropy, mutual_information, pairwise_mutual_information,
                                               total_correlation, higher_order_mutual_information, interaction_order)
from Qsun.Qdata.Classical.Qalgorithmic import compression_ratio, kolmogorov_complex, mdl_autoencoder
from Qsun.Qdata.Classical.Qtopology import (persistence, topological_complexity, normalized_topological_complexity,
                                            betti_numbers)
from Qsun.Qdata.Classical.Qprofile import complexity_profile, rank_normalize, RankNormalizer, COMPONENTS
