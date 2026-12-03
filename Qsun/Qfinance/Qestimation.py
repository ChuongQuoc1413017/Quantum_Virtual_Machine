# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Expectation values for finance: quantum amplitude estimation vs classical Monte Carlo
    E[f] with f(x) in [0, 1] and x ~ p:  QAE error O(1/M) with M = 2^t - 1 applications of the Grover operator,
    classical Monte Carlo error O(1/sqrt(M)) with M samples (quadratic speed-up)
    rescale: E[g] = g_min + (g_max - g_min) E[(g - g_min)/(g_max - g_min)] for any bounded g

References: A. Montanaro, Proc. R. Soc. A 471, 20150301 (2015); S. Woerner and D. J. Egger, npj Quantum Inf. 5, 15 (2019)
"""
import numpy as np
from Qsun.Qalgorithms.Qmonte_carlo import monte_carlo_expectation

def quantum_expectation(probabilities, values, n_count=7):
    """E[values] estimated with quantum amplitude estimation (values: any bounded function on the grid)
    return dict: estimate, exact (discrete) value, error bound ~ pi/M, oracle calls M = 2^t - 1"""
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    p = p/p.sum()
    g = np.asarray(values, dtype=float).reshape(-1)
    g_min, g_max = float(g.min()), float(g.max())
    span = g_max - g_min if g_max > g_min else 1.0
    a, probs, _ = monte_carlo_expectation(p, (g - g_min)/span, n_count)
    M = 2**n_count
    return {'estimate': g_min + span*a, 'exact': float(p @ g), 'amplitude': a,
            'error_bound': span*(np.pi/M + np.pi**2/M**2), 'oracle_calls': M - 1, 'counting_probabilities': probs}

def classical_expectation(probabilities, values, n_samples, seed=None):
    """Monte Carlo estimate of E[values] with n_samples samples, and its standard error"""
    rng = np.random.default_rng(seed)
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    g = np.asarray(values, dtype=float).reshape(-1)
    s = g[rng.choice(len(p), n_samples, p=p/p.sum())]
    return {'estimate': float(s.mean()), 'stderr': float(s.std(ddof=1)/np.sqrt(n_samples)) if n_samples > 1 else np.inf,
            'samples': n_samples}
