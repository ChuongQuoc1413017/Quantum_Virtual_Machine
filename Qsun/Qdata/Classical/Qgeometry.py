# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026 (from Qsun/Qdata.py, Jun 29, 2021)

Geometric and spectral complexity of a classical dataset X (n samples x d features)
    - intrinsic_dim_pca      : PCA effective dimension (participation ratio of the covariance spectrum)
                               d_eff = (sum_i lambda_i)^2 / sum_i lambda_i^2  in [1, d]
    - intrinsic_dim_twonn    : TwoNN intrinsic dimension (ratio mu = r_2/r_1 of the two nearest-neighbour
                               distances is Pareto(d) distributed: -log(1 - F(mu)) = d log mu)
    - kernel_effective_rank  : effective rank of the RBF kernel matrix with the median-heuristic bandwidth
                               (entropy effective rank exp(H(p)), p = normalized eigenvalues, or participation ratio)
    - spectral_complexity    : kernel effective dimension d_eff(lambda) = Tr(K (K + lambda I)^-1)
    Higher values = more complex (more independent directions, slower spectral decay).

References: C. Pere, arXiv:2509.16410 (2025), Sections 3.1.2 and 3.1.5, Table 1;
            E. Facco, M. d'Errico, A. Rodriguez, A. Laio, Sci. Rep. 7, 12140 (2017) (TwoNN);
            O. Roy and M. Vetterli, EUSIPCO (2007) (effective rank); T. Zhang, Neural Comput. 17, 2077 (2005)
"""
import numpy as np
from Qsun.Qdata._persistence import pairwise_distances

def intrinsic_dim_pca(X):
    """PCA effective dimension (sum lambda)^2 / sum lambda^2 of the covariance eigenvalues"""
    X = np.asarray(X, dtype=float)
    s = np.linalg.svd(X - X.mean(axis=0), compute_uv=False)
    lam = s**2/max(len(X) - 1, 1)
    return float(lam.sum()**2/max(np.sum(lam**2), 1e-30))

def intrinsic_dim_from_cov(dataset):
    """Return the estimated Intrinsic Dimension using the spectrum of the covariance matrix (Qsun 1.x name)"""
    return intrinsic_dim_pca(dataset)

def intrinsic_dim_twonn(X, fraction=0.9):
    """TwoNN estimate: slope through the origin of -log(1 - F) against log(mu) on the smallest `fraction` of
    the ratios mu = r_2/r_1 (points with r_1 = 0 or r_2 = r_1 are dropped; nan when fewer than 3 remain).
    It measures the dimension at the nearest-neighbour scale: noise in extra directions raises it"""
    D = pairwise_distances(X)
    np.fill_diagonal(D, np.inf)
    r = np.sort(D, axis=1)[:, :2]
    ok = (r[:, 0] > 0) & (r[:, 1] > r[:, 0])
    mu = np.sort(r[ok, 1]/r[ok, 0])
    N = len(mu)
    if N < 3:
        return float('nan')                          # discrete data (duplicate points): no valid ratio
    mu = mu[:max(int(np.floor(fraction*N)), 1)]
    F = np.arange(1, len(mu) + 1)/N                   # empirical CDF over all N ratios, then the largest are dropped
    x, y = np.log(mu), -np.log(1 - F)
    return float(np.sum(x*y)/max(np.sum(x*x), 1e-30))

def rbf_kernel(X, bandwidth=None):
    """K_ij = exp(-|x_i - x_j|^2 / (2 sigma^2)), sigma = median pairwise distance by default; return (K, sigma)"""
    D = pairwise_distances(X)
    if bandwidth is None:
        off = D[np.triu_indices(len(D), 1)]
        bandwidth = float(np.median(off)) if len(off) else 1.0
        bandwidth = bandwidth if bandwidth > 0 else 1.0
    return np.exp(-D**2/(2*bandwidth**2)), bandwidth

def effective_rank(K, method='entropy'):
    """effective rank of a positive semidefinite matrix: 'entropy' exp(-sum p log p) (Roy-Vetterli) or
    'participation' (sum lambda)^2 / sum lambda^2, with p = lambda / sum lambda; between 1 and the size"""
    lam = np.clip(np.linalg.eigvalsh((K + np.conj(K).T)/2), 0, None)
    if method == 'participation':
        return float(lam.sum()**2/max(np.sum(lam**2), 1e-30))
    if method != 'entropy':
        raise ValueError("method must be 'entropy' or 'participation'")
    p = lam[lam > 1e-12]/lam[lam > 1e-12].sum()
    return float(np.exp(-np.sum(p*np.log(p))))

def kernel_effective_rank(X, method='entropy', bandwidth=None, max_samples=1000, seed=0):
    """effective rank of the RBF kernel matrix of X (median heuristic), on at most max_samples points"""
    X = np.asarray(X, dtype=float)
    if len(X) > max_samples:
        X = X[np.random.default_rng(seed).choice(len(X), max_samples, replace=False)]
    return effective_rank(rbf_kernel(X, bandwidth)[0], method)

def spectral_complexity(kernel, lambda_K=0.1):
    """kernel effective dimension d_eff(lambda) = Tr(K (K + lambda I)^-1) = sum_i lambda_i/(lambda_i + lambda)"""
    lam = np.clip(np.linalg.eigvalsh((np.asarray(kernel) + np.conj(kernel).T)/2), 0, None)
    return float(np.sum(lam/(lam + lambda_K)))

def sepctral_complex_kernel(kernel, lambda_K=0.1):
    """Return the Spectral complexity of the Kernel matrix (Qsun 1.x name, kept for compatibility)"""
    return spectral_complexity(kernel, lambda_K)
