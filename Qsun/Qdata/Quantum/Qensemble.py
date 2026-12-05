# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Complexity of an ensemble of quantum states E = {|psi_1>, ..., |psi_N>} on n qubits (quantum data)
    - fidelity_kernel            : K_ij = |<psi_i|psi_j>|^2
    - kernel_effective_rank      : participation ratio (sum lambda)^2 / sum lambda^2 of K (1 for identical states,
                                   N for orthogonal states), or the entropy effective rank
    - ensemble_entanglement      : mean and variance of the half-cut entanglement entropy (nats)
    - ensemble_total_correlation : mean multi-information I_multi (nats)
    - ensemble_magic             : mean stabilizer Renyi-2 entropy (bits)
    - ensemble_qfi               : mean normalized collective-spin quantum Fisher information F-bar in [1/n, 1]
    - ensemble_bond_dimension    : mean MPS bond dimension, and its log2 (bits)
    - fubini_study_persistence   : quantum topological complexity
                                   C_top^(q)(E) = sum_{k >= 1} sum_i (l_{k,i} / (pi/2))^2, l = lifetimes of the
                                   Vietoris-Rips bars (H_0 excluded) under the Fubini-Study distance
                                   d(psi, phi) = arccos |<psi|phi>| (each term <= 1, pi/2 = orthogonal states)
    - ensemble_expressibility    : KL divergence between the histogram of pair fidelities of the ensemble and the
                                   Haar distribution P(F) = (D-1)(1-F)^(D-2) (lower = closer to Haar)
    - quantum_complexity_profile : all of the above in one dict

Reference: C. Pere, arXiv:2509.16410 (2025), Sections 3.2-4.2 (Eqs. 7-8) and Table 5;
           S. Sim, P. D. Johnson, A. Aspuru-Guzik, Adv. Quantum Technol. 2, 1900070 (2019) (expressibility)
"""
import numpy as np
from Qsun.Qdata._persistence import persistence_diagrams
from Qsun.Qdata.Quantum.Qentanglement import state_vector, entanglement_entropy, total_correlation
from Qsun.Qdata.Quantum.Qresources import stabilizer_magic, collective_spin_qfi, mps_bond_dimension

def ensemble_states(states, max_states=None, seed=0):
    """(N, 2^n) array of normalized states from Wavefunctions or arrays (random subsample of max_states)"""
    psi = np.array([state_vector(s) for s in states])
    if max_states is not None and len(psi) > max_states:
        psi = psi[np.random.default_rng(seed).choice(len(psi), max_states, replace=False)]
    return psi

def fidelity_kernel(states):
    psi = ensemble_states(states)
    return np.abs(psi.conj() @ psi.T)**2

def kernel_effective_rank(states, method='participation', max_states=512, seed=0):
    """effective rank of the fidelity kernel of the ensemble"""
    from Qsun.Qdata.Classical.Qgeometry import effective_rank
    return effective_rank(fidelity_kernel(ensemble_states(states, max_states, seed)), method)

def ensemble_entanglement(states, subsystem=None, max_states=512, seed=0):
    """(mean, variance) of the entanglement entropy (nats) over the ensemble"""
    values = np.array([entanglement_entropy(s, subsystem) for s in ensemble_states(states, max_states, seed)])
    return float(values.mean()), float(values.var())

def ensemble_total_correlation(states, max_states=512, seed=0):
    return float(np.mean([total_correlation(s) for s in ensemble_states(states, max_states, seed)]))

def ensemble_magic(states, max_states=128, seed=0):
    return float(np.mean([stabilizer_magic(s) for s in ensemble_states(states, max_states, seed)]))

def ensemble_qfi(states, max_states=512, seed=0):
    return float(np.mean([collective_spin_qfi(s) for s in ensemble_states(states, max_states, seed)]))

def ensemble_bond_dimension(states, epsilon=1e-2, max_states=512, seed=0):
    """(mean bond dimension, mean log2 bond dimension in bits)"""
    bonds = np.array([mps_bond_dimension(s, epsilon) for s in ensemble_states(states, max_states, seed)])
    return float(bonds.mean()), float(np.mean(np.log2(bonds)))

def fubini_study_distances(states):
    psi = ensemble_states(states)
    return np.arccos(np.clip(np.abs(psi.conj() @ psi.T), 0, 1))

def fubini_study_persistence(states, max_dim=1, max_states=100, seed=0, backend='auto'):
    """C_top^(q) = sum over H_1..H_max_dim bars of (lifetime / (pi/2))^2, Rips filtration up to pi/2
    (bars still alive at pi/2 are closed there)"""
    psi = ensemble_states(states, max_states, seed)
    D = fubini_study_distances(psi)
    np.fill_diagonal(D, 0)
    diagrams = persistence_diagrams(D, max_dim, np.pi/2, backend)
    total = 0.0
    for bars in diagrams[1:]:
        death = np.where(np.isinf(bars[:, 1]), np.pi/2, np.minimum(bars[:, 1], np.pi/2))
        total += float(np.sum((np.clip(death - bars[:, 0], 0, None)/(np.pi/2))**2))
    return total

def ensemble_expressibility(states, n_pairs=2000, bins=75, seed=0):
    """KL(P_ensemble(F) || P_Haar(F)) from the fidelities of n_pairs random pairs of distinct states"""
    psi = ensemble_states(states)
    N, D = psi.shape
    if N < 2:
        raise ValueError("the ensemble needs at least two states")
    rng = np.random.default_rng(seed)
    i = rng.integers(0, N, n_pairs)
    j = (i + rng.integers(1, N, n_pairs)) % N
    F = np.abs(np.sum(psi[i].conj()*psi[j], axis=1))**2
    edges = np.linspace(0, 1, bins + 1)
    P = np.histogram(F, bins=edges)[0]/n_pairs
    Q = (1 - edges[:-1])**(D - 1) - (1 - edges[1:])**(D - 1)
    mask = P > 0
    return float(np.sum(P[mask]*np.log(P[mask]/np.maximum(Q[mask], 1e-12))))

def quantum_complexity_profile(states, components=None, max_states=128, seed=0):
    """dict of the quantum-native complexity metrics of an ensemble (components: subset of the keys)"""
    psi = ensemble_states(states, max_states, seed)
    n = psi.shape[1].bit_length() - 1
    metrics = {
        'entanglement_mean': lambda: ensemble_entanglement(psi)[0],
        'entanglement_var': lambda: ensemble_entanglement(psi)[1],
        'total_correlation': lambda: ensemble_total_correlation(psi),
        'kernel_effective_rank': lambda: kernel_effective_rank(psi),
        'bond_bits': lambda: ensemble_bond_dimension(psi)[1],
        'qfi': lambda: ensemble_qfi(psi),
        'topology': lambda: fubini_study_persistence(psi, max_states=min(max_states, 100), seed=seed),
        'magic': lambda: ensemble_magic(psi) if n <= 10 else np.nan,
        'expressibility': lambda: ensemble_expressibility(psi, seed=seed),
    }
    components = list(metrics) if components is None else components
    return {c: metrics[c]() for c in components}
