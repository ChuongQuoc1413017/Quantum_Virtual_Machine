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

def bivariate_lognormal(n_qubits, S0, r, sigma, T, correlation=0.0, n_std=3):
    """joint distribution of two assets on 2 x n_qubits qubits (asset 1 = first register)
    marginals: exact cell probabilities of each log-normal; dependence: Gaussian copula with the given
    correlation of the log-returns (correlation = 0 gives exactly the product of the marginals)
    S0, sigma: pairs; return (grid_1, grid_2, probabilities of shape (2^n, 2^n))"""
    grids, masses, z = [], [], []
    for k in range(2):
        g, p = lognormal_distribution(n_qubits, S0[k], r, sigma[k], T, n_std=n_std)
        grids.append(g)
        masses.append(p)
        z.append((np.log(g) - (np.log(S0[k]) + (r - sigma[k]**2/2)*T))/(sigma[k]*np.sqrt(T)))
    z1, z2 = np.meshgrid(z[0], z[1], indexing='ij')
    rho = correlation
    copula = np.exp(-(rho**2*(z1**2 + z2**2) - 2*rho*z1*z2)/(2*(1 - rho**2)))/np.sqrt(1 - rho**2)
    joint = np.outer(masses[0], masses[1])*copula
    return grids[0], grids[1], joint/joint.sum()

def standard_normal():
    return _N
