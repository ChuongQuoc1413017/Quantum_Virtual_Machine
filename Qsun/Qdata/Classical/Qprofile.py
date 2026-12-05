# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Classical complexity profile v(D) and rank normalization
    complexity_profile(X): the intrinsic (encoding-independent) components of the paper, on the raw features:
        H     differential entropy (kNN)                 d_pca  PCA effective dimension
        d_2nn TwoNN intrinsic dimension                  I_2    second-order mutual information (kNN)
        I_h   higher-order mutual information            K      gzip compression ratio
        M     autoencoder description length (bits)      R      RBF kernel effective rank
        T     topological complexity (pre-specified)     T*     corrected topological complexity (l2)
      plus the interaction order and the kernel effective dimension Tr(K (K + lambda I)^-1)
    The components are not commensurate, so they are not added up: each one is rank normalized against a
    reference benchmark of datasets B (Eq. 6 of the paper)
        v_i(D) = |{D' in B : f_i(D') <= f_i(D)}| / |B|   in [0, 1]
    with the empirical CDFs frozen on the reference set (RankNormalizer.fit) and applied to new datasets.

Reference: C. Pere, arXiv:2509.16410 (2025), Sections 3.1, 4.1-4.2 and Table 1
"""
import numpy as np
from Qsun.Qdata.Classical.Qgeometry import intrinsic_dim_pca, intrinsic_dim_twonn, kernel_effective_rank, rbf_kernel, spectral_complexity
from Qsun.Qdata.Classical.Qinformation import (differential_entropy, pairwise_mutual_information,
                                                higher_order_mutual_information, interaction_order)
from Qsun.Qdata.Classical.Qalgorithmic import compression_ratio, mdl_autoencoder
from Qsun.Qdata.Classical.Qtopology import topological_complexity, normalized_topological_complexity

COMPONENTS = ('H', 'd_pca', 'd_2nn', 'I_2', 'I_h', 'K', 'M', 'R', 'T', 'T_star')

def complexity_profile(X, components=None, mi_method='ksg', max_samples=500, seed=0, lambda_K=0.1):
    """raw values of the classical complexity metrics of X (dict); components: subset of COMPONENTS plus
    'interaction_order' and 'spectral' (default: COMPONENTS)"""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array (samples x features)")
    components = COMPONENTS if components is None else components
    Xs = X if len(X) <= max_samples else X[np.random.default_rng(seed).choice(len(X), max_samples, replace=False)]
    metrics = {
        'H': lambda: differential_entropy(Xs),
        'd_pca': lambda: intrinsic_dim_pca(X),
        'd_2nn': lambda: intrinsic_dim_twonn(Xs),
        'I_2': lambda: pairwise_mutual_information(Xs, seed=seed)[0],
        'I_h': lambda: higher_order_mutual_information(Xs, method=mi_method, seed=seed)[0],
        'K': lambda: compression_ratio(X),
        'M': lambda: mdl_autoencoder(Xs, seed=seed)['bits_per_sample'],
        'R': lambda: kernel_effective_rank(Xs, seed=seed),
        'T': lambda: topological_complexity(X, seed=seed),
        'T_star': lambda: normalized_topological_complexity(X, seed=seed),
        'interaction_order': lambda: interaction_order(Xs, seed=seed),
        'spectral': lambda: spectral_complexity(rbf_kernel(Xs)[0], lambda_K),
    }
    unknown = [c for c in components if c not in metrics]
    if unknown:
        raise ValueError(f"unknown components {unknown}, choose from {sorted(metrics)}")
    return {c: metrics[c]() for c in components}

def rank_normalize(value, reference):
    """v = |{f in reference : f <= value}| / |reference| (empirical CDF of the reference values at value);
    nan values (an estimator that does not apply, e.g. TwoNN on discrete data) stay nan and are left out of the reference"""
    reference = np.asarray(reference, dtype=float)
    reference = np.sort(reference[~np.isnan(reference)])
    if np.isnan(value) or len(reference) == 0:
        return float('nan')
    return float(np.searchsorted(reference, value, side='right')/len(reference))

class RankNormalizer:
    """empirical CDFs of every component frozen on a reference set of profiles (Eq. 6 of the paper)"""
    def fit(self, profiles):
        """profiles: list of dicts from complexity_profile (or of any metrics)"""
        self.components_ = [c for c in profiles[0]]
        self.reference_ = {c: np.sort([float(p[c]) for p in profiles]) for c in self.components_}
        return self

    def transform(self, profile):
        """dict of rank-normalized components in [0, 1]"""
        return {c: rank_normalize(profile[c], self.reference_[c]) for c in self.components_ if c in profile}

    def vector(self, profile):
        """the complexity vector v(D) as an array in the order of components_"""
        return np.array([rank_normalize(profile[c], self.reference_[c]) for c in self.components_])
