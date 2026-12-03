# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Readout (measurement) errors and their mitigation
    each qubit q has a confusion matrix A_q = [[1 - p01, p10], [p01, 1 - p10]]  (A[measured, true])
    measured probabilities = (A_0 x A_1 x ... ) true probabilities  (applied qubit by qubit, no 4^n matrix)
    mitigation: apply A_q^-1 on each qubit, then (optionally) project back to a probability distribution

Reference: S. Bravyi, S. Sheldon, A. Kandala, D. C. Mckay, J. M. Gambetta, Phys. Rev. A 103, 042605 (2021)
"""
import numpy as np
from Qsun.Qwave import basis_states

def _apply_per_qubit(probabilities, matrices):
    n = len(probabilities).bit_length() - 1
    p = np.asarray(probabilities, dtype=float).reshape([2]*n)
    for q, A in enumerate(matrices):
        p = np.moveaxis(np.tensordot(A, p, axes=([1], [q])), 0, q)
    return p.reshape(-1)

def apply_readout_error(probabilities, noise_model):
    """probabilities of the measured bitstrings, given the true probabilities"""
    n = len(probabilities).bit_length() - 1
    return _apply_per_qubit(probabilities, [noise_model.readout_matrix(q) for q in range(n)])

def measure_noisy(wavefunction, n_samples, noise_model, seed=None):
    """sample bitstrings from a wavefunction (or a probability vector) with readout errors -> (bitstrings, counts)"""
    probs = wavefunction.probabilities() if hasattr(wavefunction, 'probabilities') else np.asarray(wavefunction)
    probs = apply_readout_error(np.asarray(probs, dtype=float), noise_model)
    rng = np.random.default_rng(seed)
    n = len(probs).bit_length() - 1
    inds = rng.choice(len(probs), n_samples, p=probs/probs.sum())
    inds, counts = np.unique(inds, return_counts=True)
    return basis_states(n, inds), counts

def counts_to_probabilities(bitstrings, counts, qubit_num):
    p = np.zeros(2**qubit_num)
    for b, c in zip(bitstrings, counts):
        p[int(b, 2)] += c
    return p/p.sum()

def mitigate_readout(probabilities, noise_model, project=True):
    """invert the readout errors; project=True returns the closest probability distribution (no negative entries)"""
    n = len(probabilities).bit_length() - 1
    q = _apply_per_qubit(probabilities, [np.linalg.inv(noise_model.readout_matrix(k)) for k in range(n)])
    if not project:
        return q
    # Euclidean projection onto the probability simplex
    u = np.sort(q)[::-1]
    css = np.cumsum(u)
    rho = np.nonzero(u*np.arange(1, len(u) + 1) > (css - 1))[0][-1]
    theta = (css[rho] - 1)/(rho + 1)
    return np.maximum(q - theta, 0)
