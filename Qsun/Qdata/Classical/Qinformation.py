# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Information-theoretic complexity of a classical dataset X (n samples x d features)
    - differential_entropy : h(X) = -int p log p, Kozachenko-Leonenko k-nearest-neighbour estimator (nats)
                             h = psi(n) - psi(k) + log V_d + (d/n) sum_i log rho_i,  rho_i = distance to the k-th
                             neighbour, V_d = volume of the unit d-ball; h(aX) = h(X) + d log|a|
    - mutual_information   : I(X;Y) by the Kraskov-Stoegbauer-Grassberger estimator (KSG, algorithm 1, max-norm)
    - pairwise_mutual_information : second-order MI I_2 = mean of I(x_i; x_j) over (up to max_pairs) feature pairs
    - total_correlation    : multi-information TC(x_1..x_m) = sum h(x_i) - h(x_1..x_m), by KSG (default) or by
                             MINE (a neural Donsker-Varadhan lower bound, as in the paper)
    - higher_order_mutual_information : I_h = mean total correlation of random feature subsets of order 3, 4, 5
    - interaction_order    : the highest k such that max |E[prod_j (x_ij - E x_ij)]| > epsilon over k distinct
                             (standardized) features
    All in nats; higher = more complex (more spread, more dependence, higher-order structure).
    The kNN estimators assume continuous data: duplicate points (discrete features) give zero neighbour distances,
    so the entropy tends to -infinity and the mutual information is overestimated (add a small jitter or use
    discrete estimators for such data).

References: C. Pere, arXiv:2509.16410 (2025), Sections 3.1.1, 3.1.3 and Table 1;
            L. F. Kozachenko and N. N. Leonenko, Probl. Inf. Transm. 23, 95 (1987);
            A. Kraskov, H. Stoegbauer, P. Grassberger, Phys. Rev. E 69, 066138 (2004);
            M. I. Belghazi et al., ICML (2018) (MINE)
"""
import itertools
import math
import numpy as np
from Qsun.Qdata._persistence import pairwise_distances

def _digamma(x):
    """digamma function (recurrence + asymptotic series), vectorized for x > 0"""
    x = np.asarray(x, dtype=float).copy()
    result = np.zeros_like(x)
    while np.any(x < 6):
        small = x < 6
        result[small] -= 1/x[small]
        x[small] += 1
    inv, inv2 = 1/x, 1/x**2
    result += np.log(x) - inv/2 - inv2*(1/12 - inv2*(1/120 - inv2/252))
    return result

def differential_entropy(X, k=4):
    """Kozachenko-Leonenko estimate of the differential entropy (nats)"""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    n, d = X.shape
    if n <= k:
        raise ValueError("need more samples than k")
    D = pairwise_distances(X)
    np.fill_diagonal(D, np.inf)
    rho = np.sort(D, axis=1)[:, k - 1]
    log_volume = d/2*math.log(math.pi) - math.lgamma(d/2 + 1)
    return float(_digamma(n) - _digamma(k) + log_volume + d*np.mean(np.log(rho + 1e-12)))

def _chebyshev(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    return np.max(np.abs(X[:, None, :] - X[None, :, :]), axis=2)

def total_correlation_ksg(X, k=3):
    """KSG estimate of the multi-information of the columns of X (nats):
    TC = psi(k) + (m - 1) psi(n) - < sum_j psi(n_j + 1) >, n_j = points within the k-NN max-norm radius in column j"""
    X = np.asarray(X, dtype=float)
    n, m = X.shape
    D = _chebyshev(X)
    np.fill_diagonal(D, np.inf)
    eps = np.sort(D, axis=1)[:, k - 1]
    total = 0.0
    for j in range(m):
        Dj = np.abs(X[:, j][:, None] - X[:, j][None, :])
        np.fill_diagonal(Dj, np.inf)
        counts = np.sum(Dj < eps[:, None], axis=1)
        total += np.mean(_digamma(counts + 1))
    return float(max(_digamma(k) + (m - 1)*_digamma(n) - total, 0.0))

def mutual_information(x, y, k=3):
    """KSG estimate of I(x; y) in nats (x, y: 1D samples or 2D blocks of features)"""
    x = np.asarray(x, dtype=float).reshape(len(x), -1)
    y = np.asarray(y, dtype=float).reshape(len(y), -1)
    n = len(x)
    D = np.maximum(_chebyshev(x), _chebyshev(y))
    np.fill_diagonal(D, np.inf)
    eps = np.sort(D, axis=1)[:, k - 1]
    Dx, Dy = _chebyshev(x), _chebyshev(y)
    np.fill_diagonal(Dx, np.inf)
    np.fill_diagonal(Dy, np.inf)
    nx = np.sum(Dx < eps[:, None], axis=1)
    ny = np.sum(Dy < eps[:, None], axis=1)
    return float(max(_digamma(k) + _digamma(n) - np.mean(_digamma(nx + 1) + _digamma(ny + 1)), 0.0))

def _subsample(X, max_samples, seed):
    X = np.asarray(X, dtype=float)
    if len(X) > max_samples:
        X = X[np.random.default_rng(seed).choice(len(X), max_samples, replace=False)]
    return X

def pairwise_mutual_information(X, k=3, max_pairs=200, max_samples=1000, seed=0):
    """second-order mutual information I_2: mean KSG I(x_i; x_j) over random feature pairs; return (mean, standard error)"""
    X = _subsample(X, max_samples, seed)
    pairs = list(itertools.combinations(range(X.shape[1]), 2))
    if not pairs:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    if len(pairs) > max_pairs:
        pairs = [pairs[i] for i in rng.choice(len(pairs), max_pairs, replace=False)]
    values = np.array([mutual_information(X[:, i], X[:, j], k) for i, j in pairs])
    return float(values.mean()), float(values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else 0.0

def _mine(X, hidden=64, steps=300, lr=1e-3, batch=256, seed=0):
    """MINE estimate of the total correlation: critic T: R^m -> R (m -> hidden -> hidden -> 1, ReLU, Adam),
    Donsker-Varadhan bound E_joint[T] - log E_product[exp T]; the product of the marginals is sampled by
    permuting every column independently"""
    rng = np.random.default_rng(seed)
    X = (X - X.mean(axis=0))/np.maximum(X.std(axis=0), 1e-12)
    n, m = X.shape
    sizes = [m, hidden, hidden, 1]
    W = [rng.normal(0, np.sqrt(2/a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
    B = [np.zeros(b) for b in sizes[1:]]
    params = W + B
    first, second = [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params]
    def marginal(Z):
        return np.column_stack([Z[rng.permutation(len(Z)), j] for j in range(m)])
    def forward(Z):
        a, cache = Z, []
        for layer in range(3):
            z = a @ W[layer] + B[layer]
            cache.append((a, z))
            a = np.maximum(z, 0) if layer < 2 else z
        return a[:, 0], cache
    def backward(cache, grad_out):
        grads_W, grads_B = [None]*3, [None]*3
        g = grad_out[:, None]
        for layer in (2, 1, 0):
            a, z = cache[layer]
            if layer < 2:
                g = g*(z > 0)
            grads_W[layer] = a.T @ g
            grads_B[layer] = g.sum(axis=0)
            g = g @ W[layer].T
        return grads_W + grads_B
    moving = None
    for step in range(1, steps + 1):
        idx = rng.choice(n, min(batch, n), replace=False)
        joint = X[idx]
        product = marginal(X)[rng.choice(n, len(idx), replace=False)]
        tj, cj = forward(joint)
        tm, cm = forward(product)
        e = np.exp(tm - tm.max())
        mean_e = e.mean()*np.exp(tm.max())
        moving = mean_e if moving is None else 0.99*moving + 0.01*mean_e        # bias-corrected denominator
        # maximize mean(T_joint) - log mean(exp T_marg): gradient ascent (Adam on the negative)
        gj = -np.ones_like(tj)/len(tj)
        gm = np.exp(tm)/(len(tm)*max(moving, 1e-300))
        grads = [a + b for a, b in zip(backward(cj, gj), backward(cm, gm))]
        for p, g, m1, m2 in zip(params, grads, first, second):
            m1 *= 0.9
            m1 += 0.1*g
            m2 *= 0.999
            m2 += 0.001*g*g
            p -= lr*(m1/(1 - 0.9**step))/(np.sqrt(m2/(1 - 0.999**step)) + 1e-8)
    tj, _ = forward(X)
    tm, _ = forward(marginal(X))
    value = tj.mean() - (np.log(np.mean(np.exp(tm - tm.max()))) + tm.max())
    return float(max(value, 0.0))

def total_correlation(X, method='ksg', k=3, seed=0, **mine):
    """multi-information of the columns of X (nats): method 'ksg' (Kraskov estimator) or 'mine' (neural bound)"""
    X = np.asarray(X, dtype=float)
    if method == 'ksg':
        return total_correlation_ksg(X, k)
    if method == 'mine':
        return _mine(X, seed=seed, **mine)
    raise ValueError("method must be 'ksg' or 'mine'")

def higher_order_mutual_information(X, orders=(3, 4, 5), n_subsets=3, method='ksg', k=3, max_samples=1000, seed=0, **mine):
    """higher-order mutual information I_h: mean total correlation of n_subsets random feature subsets of each
    order (orders larger than the number of features are skipped); return (mean, standard error)"""
    X = _subsample(X, max_samples, seed)
    rng = np.random.default_rng(seed)
    values = []
    for order in orders:
        if order > X.shape[1]:
            continue
        for s in range(n_subsets):
            cols = rng.choice(X.shape[1], order, replace=False)
            values.append(total_correlation(X[:, cols], method, k, seed + s, **mine))
    if not values:
        return 0.0, 0.0
    values = np.array(values)
    return float(values.mean()), float(values.std(ddof=1)/np.sqrt(len(values))) if len(values) > 1 else 0.0

def interaction_order(X, epsilon=0.1, max_order=6, max_subsets=500, seed=0):
    """highest order k such that max over k distinct standardized features of |E[prod_j (x_ij - E x_ij)]| > epsilon
    (the central-moment cumulant of the paper; 1 if no pair exceeds epsilon); at most max_subsets random subsets
    are checked per order"""
    X = np.asarray(X, dtype=float)
    Z = (X - X.mean(axis=0))/np.maximum(X.std(axis=0), 1e-12)
    rng = np.random.default_rng(seed)
    d = Z.shape[1]
    best = 1
    for order in range(2, min(max_order, d) + 1):
        n_subsets = math.comb(d, order)
        if n_subsets <= max_subsets:
            subsets = itertools.combinations(range(d), order)
        else:
            subsets = (rng.choice(d, order, replace=False) for _ in range(max_subsets))
        largest = max(abs(np.mean(np.prod(Z[:, list(s)], axis=1))) for s in subsets)
        if largest > epsilon:
            best = order
    return best
