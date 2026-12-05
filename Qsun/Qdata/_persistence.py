# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Vietoris-Rips persistent homology from a distance matrix (shared by Qdata.Classical and Qdata.Quantum)
    uses ripser (https://ripser.scikit-tda.org) when it is installed, otherwise a NumPy/Python implementation:
        H_0 : union-find over the edges sorted by length (exact, any size)
        H_1, H_2 : standard column reduction of the boundary matrices over Z/2
                   (fine for ~100 points in H_1 and ~40 points in H_2: subsample larger sets)
    bars are (birth, death) pairs; death = inf for classes that never die below the threshold

Reference: H. Edelsbrunner and J. Harer, Computational Topology, AMS (2010); U. Bauer, J. Appl. Comput. Topol. 5,
           391 (2021) (Ripser)
"""
import itertools
import numpy as np

def _ripser(D, max_dim, threshold):
    try:
        from ripser import ripser
    except ImportError:
        return None
    result = ripser(D, maxdim=max_dim, distance_matrix=True, thresh=threshold)
    return [np.asarray(d, dtype=float).reshape(-1, 2) for d in result['dgms']]

def _h0(D, threshold):
    n = len(D)
    i, j = np.triu_indices(n, 1)
    w = D[i, j]
    keep = w <= threshold
    order = np.argsort(w[keep], kind='stable')
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    bars = []
    for e in order:
        a, b = find(i[keep][e]), find(j[keep][e])
        if a != b:
            parent[max(a, b)] = min(a, b)
            bars.append((0.0, float(w[keep][e])))
    roots = sum(1 for v in range(n) if find(v) == v)
    bars += [(0.0, np.inf)]*roots
    return np.array(bars, dtype=float).reshape(-1, 2)

def _reduce(columns, n_rows):
    """reduce boundary columns (each a set of row indices, columns in filtration order);
    return dict pivot row -> column index (the persistence pairs)"""
    pivots = {}
    reduced = []
    for c, column in enumerate(columns):
        column = set(column)
        while column:
            low = max(column)
            if low not in pivots:
                pivots[low] = c
                break
            column ^= reduced[pivots[low]]
        reduced.append(column)
    return pivots

def _higher(D, max_dim, threshold):
    """H_1 (and H_2) bars by matrix reduction"""
    n = len(D)
    diagrams = []
    # simplices of dimension 1..max_dim + 1 with their filtration values, in filtration order
    simplices, values, index = {}, {}, {}
    for dim in range(1, max_dim + 2):
        items = []
        for s in itertools.combinations(range(n), dim + 1):
            v = max(D[a, b] for a, b in itertools.combinations(s, 2))
            if v <= threshold:
                items.append((v, dim, s))
        items.sort()
        simplices[dim] = [s for v, d, s in items]
        values[dim] = np.array([v for v, d, s in items])
        index[dim] = {s: k for k, s in enumerate(simplices[dim])}
    for dim in range(1, max_dim + 1):
        rows, cols = simplices[dim], simplices[dim + 1]
        boundary = [[index[dim][f] for f in itertools.combinations(s, dim + 1)] for s in cols]
        pivots = _reduce(boundary, len(rows))
        # positive simplices of dimension dim: not the pivot of a (dim)-boundary reduction one level down
        if dim == 1:
            negative = _negative_edges(D, rows)
        else:
            negative = negative_next
        bars = []
        for r in range(len(rows)):
            if r in negative:
                continue
            birth = values[dim][r]
            if r in pivots:
                death = values[dim + 1][pivots[r]]
                if death > birth:
                    bars.append((birth, death))
            else:
                bars.append((birth, np.inf))
        negative_next = set(pivots.values())
        diagrams.append(np.array(bars, dtype=float).reshape(-1, 2))
    return diagrams

def _negative_edges(D, edges):
    """edges that merge two components (they kill H_0 classes)"""
    parent = list(range(len(D)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    negative = set()
    for k, (a, b) in enumerate(edges):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
            negative.add(k)
    return negative

def persistence_diagrams(D, max_dim=1, threshold=np.inf, backend='auto'):
    """Vietoris-Rips persistence diagrams [H_0, ..., H_max_dim] of the distance matrix D
    backend: 'auto' (ripser if installed), 'ripser' or 'numpy'"""
    D = np.asarray(D, dtype=float)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError("D must be a square distance matrix")
    if backend in ('auto', 'ripser'):
        result = _ripser(D, max_dim, threshold)
        if result is not None:
            return result
        if backend == 'ripser':
            raise ImportError("ripser is not installed (pip install ripser)")
    diagrams = [_h0(D, threshold)]
    if max_dim >= 1:
        diagrams += _higher(D, max_dim, threshold)
    return diagrams

def pairwise_distances(X):
    """Euclidean distance matrix of the rows of X"""
    X = np.asarray(X, dtype=float)
    sq = np.sum(X**2, axis=1)
    return np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2*X @ X.T, 0.0))
