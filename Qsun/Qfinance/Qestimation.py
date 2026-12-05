# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Expectation values for finance: quantum amplitude estimation vs classical Monte Carlo
    E[f] with f(x) in [0, 1] and x ~ p:  QAE error O(1/M) with M = 2^t - 1 applications of the Grover operator,
    classical Monte Carlo error O(1/sqrt(M)) with M samples (quadratic speed-up)
    rescale: E[g] = g_min + (g_max - g_min) E[(g - g_min)/(g_max - g_min)] for any bounded g

Updated on Saturday Dec 05, 2026: method='iae' uses iterative amplitude estimation (Qiterative_estimation)
instead of phase estimation, with a target precision epsilon and a confidence level 1 - alpha;
estimate_objective estimates P(objective = 1) of any prepared circuit (e.g. from Qstate_preparation).

References: A. Montanaro, Proc. R. Soc. A 471, 20150301 (2015); S. Woerner and D. J. Egger, npj Quantum Inf. 5, 15 (2019)
"""
import numpy as np
from Qsun.Qalgorithms.Qmonte_carlo import monte_carlo_expectation, monte_carlo_state, amplitude_estimation
from Qsun.Qfinance.Qiterative_estimation import iterative_amplitude_estimation

def quantum_expectation(probabilities, values, n_count=7, method='qpe', epsilon=0.01, alpha=0.05, shots=100,
                        confidence='beta', seed=None):
    """E[values] estimated with quantum amplitude estimation (values: any bounded function on the grid)
    method='qpe': phase estimation with n_count counting qubits
        return dict: estimate, exact (discrete) value, error bound ~ pi/M, oracle calls M = 2^t - 1
    method='iae': iterative amplitude estimation, +-epsilon on the rescaled amplitude with confidence 1 - alpha
        return dict: estimate, exact, error_bound (half-width of the confidence interval), confidence_interval,
                     oracle_calls (Grover applications over all shots), shots, rounds"""
    p = np.asarray(probabilities, dtype=float).reshape(-1)
    p = p/p.sum()
    g = np.asarray(values, dtype=float).reshape(-1)
    g_min, g_max = float(g.min()), float(g.max())
    span = g_max - g_min if g_max > g_min else 1.0
    if method == 'iae':
        state = monte_carlo_state(p, (g - g_min)/span)
        r = iterative_amplitude_estimation(state, np.arange(1, len(state), 2), epsilon, alpha, shots, confidence, seed)
        low, high = r['confidence_interval']
        return {'estimate': g_min + span*r['estimate'], 'exact': float(p @ g), 'amplitude': r['estimate'],
                'error_bound': span*(high - low)/2, 'confidence_interval': (g_min + span*low, g_min + span*high),
                'oracle_calls': r['oracle_calls'], 'shots': r['shots'], 'rounds': r['rounds'], 'max_depth': r['max_depth']}
    if method != 'qpe':
        raise ValueError("method must be 'qpe' or 'iae'")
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

def estimate_objective(circuit, objective, method='iae', n_count=7, epsilon=0.01, alpha=0.05, shots=100,
                       confidence='beta', seed=None):
    """estimate a = P(objective qubit = 1) of a prepared circuit A|0> (Qsun wavefunction) with amplitude
    estimation: method 'iae' (iterative) or 'qpe' (n_count counting qubits); return dict(estimate, exact, ...)"""
    state = np.asarray(circuit.amplitude)
    n = circuit.qubit_num
    index = np.arange(2**n)
    good = index[(index >> (n - 1 - objective)) & 1 == 1]
    exact = float(np.sum(np.abs(state[good])**2))
    if method == 'iae':
        r = iterative_amplitude_estimation(state, good, epsilon, alpha, shots, confidence, seed)
        r['error_bound'] = (r['confidence_interval'][1] - r['confidence_interval'][0])/2
        return r
    if method != 'qpe':
        raise ValueError("method must be 'qpe' or 'iae'")
    a, probs, _ = amplitude_estimation(state, good, n_count)
    M = 2**n_count
    return {'estimate': a, 'exact': exact, 'error_bound': np.pi/M + np.pi**2/M**2, 'oracle_calls': M - 1,
            'counting_probabilities': probs}
