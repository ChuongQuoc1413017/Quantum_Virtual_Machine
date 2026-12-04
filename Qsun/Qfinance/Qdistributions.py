# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Discretized probability distributions for quantum finance (loaded as amplitudes sqrt(p_i) on n qubits)
    - lognormal_distribution : terminal price S_T of geometric Brownian motion (Black-Scholes model),
                               ln S_T ~ N(ln S0 + (r - sigma^2/2) T, sigma^2 T), grid on mean +- 3 std
    - normal_distribution    : truncated normal on 2^n points
    - bivariate_lognormal    : two correlated assets (2n qubits)
Probabilities are the probability mass of the interval around each grid point (CDF differences), renormalized.
Loading the distribution is done exactly here; on hardware it needs a state-preparation circuit
(e.g. Grover-Rudolph, or a trained quantum GAN: Zoufal, Lucchi, Woerner, npj Quantum Inf. 5, 103 (2019)).
"""
import numpy as np
from statistics import NormalDist

_N = NormalDist()

def _interval_masses(grid, cdf):
    """probability of the cell around every grid point (cells split at the midpoints)"""
    edges = np.concatenate([[-np.inf], (grid[1:] + grid[:-1])/2, [np.inf]])
    masses = np.array([cdf(b) - cdf(a) for a, b in zip(edges[:-1], edges[1:])])
    return masses/masses.sum()

def normal_distribution(n_qubits, mu=0.0, sigma=1.0, bounds=None):
    """(grid, probabilities) of a normal distribution truncated to bounds (default mu +- 3 sigma)"""
    low, high = bounds if bounds is not None else (mu - 3*sigma, mu + 3*sigma)
    grid = np.linspace(low, high, 2**n_qubits)
    dist = NormalDist(mu, sigma)
    return grid, _interval_masses(grid, dist.cdf)

def lognormal_distribution(n_qubits, S0, r, sigma, T, bounds=None, n_std=3):
    """(price grid, probabilities) of S_T under the risk-neutral Black-Scholes model
    grid on mean +- n_std standard deviations of S_T (wider grid: smaller truncation error, coarser cells)"""
    m = np.log(S0) + (r - sigma**2/2)*T
    s = sigma*np.sqrt(T)
    mean = np.exp(m + s**2/2)
    std = mean*np.sqrt(np.exp(s**2) - 1)
    low, high = bounds if bounds is not None else (max(1e-12, mean - n_std*std), mean + n_std*std)
    grid = np.linspace(low, high, 2**n_qubits)
    dist = NormalDist(m, s)
    cdf = lambda x: 0.0 if x <= 0 else (1.0 if x == np.inf else dist.cdf(np.log(x)))
    return grid, _interval_masses(grid, cdf)

def _log_edges(grid, mu, s):
    """cell edges of a price grid (midpoints, -inf / +inf at the ends) in standard-normal units of ln S"""
    mid = (grid[1:] + grid[:-1])/2
    inner = np.where(mid > 0, (np.log(np.maximum(mid, 1e-300)) - mu)/s, -np.inf)
    return np.concatenate([[-np.inf], inner, [np.inf]])

def _bivariate_cell_masses(e1, e2, rho, n_nodes=48):
    """P(z1 in cell i, z2 in cell j) for a standard bivariate normal with correlation rho, cells given by the
    edges e1, e2: P = int_{Phi(a)}^{Phi(b)} [Phi((d - rho x)/s) - Phi((c - rho x)/s)] du, x = Phi^-1(u),
    s = sqrt(1 - rho^2) (Gauss-Legendre in u on every cell; closed form for rho = +-1)"""
    Phi = np.vectorize(_N.cdf, otypes=[float])
    u1, u2 = Phi(e1), Phi(e2)
    if abs(rho) >= 1 - 1e-12:
        if rho > 0:                                   # z2 = z1
            low = np.maximum(u1[:-1, None], u2[None, :-1])
            high = np.minimum(u1[1:, None], u2[None, 1:])
        else:                                         # z2 = -z1: z2 in [c, d] <=> u1 in [1 - Phi(d), 1 - Phi(c)]
            low = np.maximum(u1[:-1, None], 1 - u2[None, 1:])
            high = np.minimum(u1[1:, None], 1 - u2[None, :-1])
        return np.maximum(high - low, 0.0)
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    s = np.sqrt(1 - rho**2)
    masses = np.zeros((len(e1) - 1, len(e2) - 1))
    for i in range(len(e1) - 1):
        a, b = u1[i], u1[i + 1]
        if b <= a:
            continue
        u = np.clip(a + (b - a)*(nodes + 1)/2, 1e-300, 1 - 1e-16)
        x = np.array([_N.inv_cdf(v) for v in u])
        cond = Phi((e2[None, :] - rho*x[:, None])/s)              # P(z2 <= edge | z1 = x)
        masses[i] = (b - a)/2*(weights @ np.diff(cond, axis=1))
    return masses

def bivariate_lognormal(n_qubits, S0, r, sigma, T, correlation=0.0, n_std=3):
    """joint distribution of two assets on 2 x n_qubits qubits (asset 1 = first register)
    log-returns jointly normal with the given correlation (Gaussian copula); the probability of every cell is
    the bivariate-normal mass of the rectangle, so both marginals are the exact cell probabilities of each
    log-normal (correlation = 0 gives the product of the marginals, +-1 a co-/counter-monotone coupling)
    S0, sigma: pairs; return (grid_1, grid_2, probabilities of shape (2^n, 2^n))

    Updated on Friday Dec 04, 2026: the joint was the product of the marginals times the copula density at the
    grid points, which changed the marginals for correlation != 0 (n = 3, rho = 0.9: mean 103.95 instead of
    105.06) and gave NaN for correlation = +-1"""
    if not -1 <= correlation <= 1:
        raise ValueError("correlation must be in [-1, 1]")
    grids, edges = [], []
    for k in range(2):
        g, _ = lognormal_distribution(n_qubits, S0[k], r, sigma[k], T, n_std=n_std)
        grids.append(g)
        edges.append(_log_edges(g, np.log(S0[k]) + (r - sigma[k]**2/2)*T, sigma[k]*np.sqrt(T)))
    joint = _bivariate_cell_masses(edges[0], edges[1], float(correlation))
    return grids[0], grids[1], joint/joint.sum()

def standard_normal():
    return _N
