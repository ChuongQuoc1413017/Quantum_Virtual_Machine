# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Topological complexity of a classical dataset X (Vietoris-Rips persistent homology of the point cloud)
    - persistence          : persistence diagrams [H_0, ..., H_max_dim] (ripser if installed, else NumPy)
    - topological_complexity : the paper's pre-specified C_top(D) = sum_k w_k Pers_k(D), Pers_k = total lifetime
                               of the k-dimensional bars (H_0 included, Rips filtration truncated at
                               max_edge_fraction x diameter, not normalized). Kept for comparison: the paper shows
                               that it is dominated by H_0 and by the scale of the data (Appendix B)
    - normalized_topological_complexity : the corrected estimator T*: untruncated Rips filtration, H_0 excluded,
                               lifetimes divided by the diameter of the point cloud, summarized by
                               'l2' sum L^2 (default, threshold-free), 'total' sum L, 'max' max L,
                               'count' #{L > theta}, 'sigsum' sum_{L > theta} L; scale invariant
    - betti_numbers        : number of bars longer than theta (relative to the diameter) in every dimension

References: C. Pere, arXiv:2509.16410 (2025), Sections 3.1.6, 4.2 and Appendix B;
            H. Edelsbrunner and J. Harer, Computational Topology, AMS (2010); G. Carlsson, Bull. AMS 46, 255 (2009)
"""
import numpy as np
from Qsun.Qdata._persistence import persistence_diagrams, pairwise_distances

def _cloud(X, max_samples, seed, mahalanobis=False):
    X = np.asarray(X, dtype=float)
    if len(X) > max_samples:
        X = X[np.random.default_rng(seed).permutation(len(X))[:max_samples]]
    if mahalanobis:
        X = X - X.mean(axis=0)
        cov = np.atleast_2d(np.cov(X, rowvar=False))
        lam, V = np.linalg.eigh(cov)
        X = X @ V/np.sqrt(np.maximum(lam, 1e-12))
    return X

def persistence(X, max_dim=1, max_samples=100, seed=0, threshold=np.inf, backend='auto'):
    """Vietoris-Rips persistence diagrams of the rows of X (subsampled to max_samples points)"""
    return persistence_diagrams(pairwise_distances(_cloud(X, max_samples, seed)), max_dim, threshold, backend)

def topological_complexity(X, max_dim=1, weights=None, max_edge_fraction=0.5, max_samples=100, seed=42, backend='auto'):
    """C_top = sum_k w_k * total lifetime of the H_k bars (H_0 included, filtration truncated at
    max_edge_fraction x diameter, infinite bars closed at the truncation); not scale invariant"""
    cloud = _cloud(X, max_samples, seed)
    D = pairwise_distances(cloud)
    threshold = max_edge_fraction*D.max()
    diagrams = persistence_diagrams(D, max_dim, threshold, backend)
    weights = np.ones(max_dim + 1) if weights is None else np.asarray(weights, dtype=float)
    total = 0.0
    for k, bars in enumerate(diagrams):
        death = np.where(np.isinf(bars[:, 1]), threshold, bars[:, 1])
        total += weights[k]*float(np.sum(np.clip(death - bars[:, 0], 0, None)))
    return float(total)

def _normalized_lifetimes(diagrams, diameter):
    lifetimes = []
    for bars in diagrams[1:]:                               # H_0 excluded
        death = np.where(np.isinf(bars[:, 1]), diameter, bars[:, 1])
        lifetimes.append(np.clip(death - bars[:, 0], 0, None)/diameter)
    L = np.concatenate(lifetimes) if lifetimes else np.zeros(0)
    return L[L > 0]

def normalized_topological_complexity(X, max_dim=1, measure='l2', theta=0.10, max_samples=100, seed=0,
                                      mahalanobis=False, backend='auto'):
    """corrected topological complexity T* (H_0 excluded, untruncated filtration, lifetimes / diameter)
    measure: 'l2' (default), 'total', 'max', 'count' or 'sigsum'"""
    cloud = _cloud(X, max_samples, seed, mahalanobis)
    D = pairwise_distances(cloud)
    diameter = D.max()
    if diameter == 0:
        return 0.0
    L = _normalized_lifetimes(persistence_diagrams(D, max_dim, np.inf, backend), diameter)
    if measure == 'l2':
        return float(np.sum(L**2))
    if measure == 'total':
        return float(np.sum(L))
    if measure == 'max':
        return float(L.max()) if len(L) else 0.0
    if measure == 'count':
        return int(np.sum(L > theta))
    if measure == 'sigsum':
        return float(np.sum(L[L > theta]))
    raise ValueError("measure must be 'l2', 'total', 'max', 'count' or 'sigsum'")

def betti_numbers(X, max_dim=1, theta=0.10, max_samples=100, seed=0, backend='auto'):
    """number of bars with lifetime > theta x diameter in H_0 .. H_max_dim (H_0 counts the infinite bar)"""
    cloud = _cloud(X, max_samples, seed)
    D = pairwise_distances(cloud)
    diameter = max(D.max(), 1e-300)
    counts = []
    for bars in persistence_diagrams(D, max_dim, np.inf, backend):
        death = np.where(np.isinf(bars[:, 1]), np.inf, bars[:, 1])
        counts.append(int(np.sum((death - bars[:, 0])/diameter > theta)))
    return counts
