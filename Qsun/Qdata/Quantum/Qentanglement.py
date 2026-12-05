# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026 (EntanglementEntropy from Qsun/Qdata.py, Dec 21, 2025)

Entanglement and correlation complexity of a pure quantum state |psi> on n qubits (natural logarithms: nats)
    - entanglement_entropy        : S(rho_A) = -Tr rho_A log rho_A, rho_A = Tr_B |psi><psi|; default half cut
                                    A = qubits 0..n/2-1 (0 for product states, ln 2 for a GHZ half cut)
    - quantum_mutual_information  : I(A:B) = S(rho_A) + S(rho_B) - S(rho_AB) for disjoint subsystems A, B
    - total_correlation           : multi-information sum_q S(rho_q) - S(rho_{all qubits}) (n ln 2 for GHZ)
    - EntanglementEntropy         : class interface (Qsun 1.x), von Neumann entropy in any base
Higher = more entanglement / correlation (and usually a higher classical simulation cost).

Reference: C. Pere, arXiv:2509.16410 (2025), Sections 3.2.1-3.2.2 (Eq. 4); M. A. Nielsen and I. L. Chuang, Ch. 11
"""
import numpy as np

def state_vector(state):
    """normalized amplitude vector of a Wavefunction or an array"""
    psi = np.asarray(getattr(state, 'amplitude', state), dtype=complex).reshape(-1)
    norm = np.linalg.norm(psi)
    if norm == 0 or len(psi) & (len(psi) - 1):
        raise ValueError("a state needs 2^n amplitudes, not all zero")
    return psi/norm

def reduced_density_matrix(state, subsystem):
    """rho_A = Tr_B |psi><psi| for A = subsystem (list of qubits, in the given order)"""
    psi = state_vector(state)
    n = len(psi).bit_length() - 1
    subsystem = list(subsystem)
    if len(set(subsystem)) != len(subsystem) or not all(0 <= q < n for q in subsystem):
        raise ValueError(f"subsystem must hold distinct qubits in [0, {n - 1}]")
    m = psi.reshape([2]*n)
    m = np.moveaxis(m, subsystem, list(range(len(subsystem)))).reshape(2**len(subsystem), -1)
    return m @ m.conj().T

def _entropy(rho, base=np.e):
    lam = np.clip(np.linalg.eigvalsh((rho + rho.conj().T)/2), 0, 1)
    lam = lam[lam > 1e-12]
    return float(-np.sum(lam*np.log(lam))/np.log(base))

def entanglement_entropy(state, subsystem=None, base=np.e):
    """von Neumann entropy of rho_A (default A = first half of the qubits), in nats by default"""
    psi = state_vector(state)
    n = len(psi).bit_length() - 1
    subsystem = list(range(n//2)) if subsystem is None else list(subsystem)
    if not subsystem or len(subsystem) == n:
        return 0.0
    return _entropy(reduced_density_matrix(psi, subsystem), base)

def quantum_mutual_information(state, subsystem_A, subsystem_B, base=np.e):
    """I(A:B) = S(rho_A) + S(rho_B) - S(rho_AB) for disjoint qubit sets A and B"""
    A, B = list(subsystem_A), list(subsystem_B)
    if set(A) & set(B):
        raise ValueError("A and B must be disjoint")
    psi = state_vector(state)
    return (_entropy(reduced_density_matrix(psi, A), base) + _entropy(reduced_density_matrix(psi, B), base)
            - _entropy(reduced_density_matrix(psi, A + B), base))

def total_correlation(state, qubits=None, base=np.e):
    """multi-information sum_q S(rho_q) - S(rho_Q) over the qubits Q (default all: then S(rho_Q) = 0)"""
    psi = state_vector(state)
    n = len(psi).bit_length() - 1
    qubits = list(range(n)) if qubits is None else list(qubits)
    singles = sum(_entropy(reduced_density_matrix(psi, [q]), base) for q in qubits)
    joint = 0.0 if len(qubits) == n else _entropy(reduced_density_matrix(psi, qubits), base)
    return float(singles - joint)


class EntanglementEntropy:
    
    def __init__(self, wavefunction):
        self.wavefunction = wavefunction
        self.n_qubits = wavefunction.qubit_num
    
    def reduced_density_matrix(self, keep_qubits):
        amplitudes = np.asarray(self.wavefunction.amplitude)
        
        if not all(0 <= q < self.n_qubits for q in keep_qubits):
            raise ValueError(f"keep_qubits must be in range [0, {self.n_qubits - 1}]")
        
        # Updated on Thursday Dec 03, 2026: rho_A = psi psi^dagger with psi reshaped as (kept, traced out)
        dim_reduced = 2 ** len(keep_qubits)
        psi = amplitudes.reshape([2]*self.n_qubits)
        psi = np.moveaxis(psi, list(keep_qubits), list(range(len(keep_qubits)))).reshape(dim_reduced, -1)
        reduced_rho = psi @ np.conj(psi).T
        
        return reduced_rho
    
    def von_neumann_entropy(self, keep_qubits=None, base=2):
        if keep_qubits is None:
            rho = np.outer(self.wavefunction.amplitude, np.conj(self.wavefunction.amplitude))
        else:
            rho = self.reduced_density_matrix(keep_qubits)
        
        eigenvalues = np.linalg.eigvalsh(rho)
        eigenvalues = eigenvalues[eigenvalues > 1e-12]
        
        if base == 2:
            entropy = -np.sum(eigenvalues * np.log2(eigenvalues))
        elif base == np.e:
            entropy = -np.sum(eigenvalues * np.log(eigenvalues))
        else:
            entropy = -np.sum(eigenvalues * np.log(eigenvalues) / np.log(base))
        
        return entropy
    
    def entanglement_entropy(self, bipartition, base=2):
        # Updated on Friday Dec 04, 2026: a tuple of two qubit indices such as (0, 1) is subsystem A, not the pair (A, B)
        if isinstance(bipartition, tuple) and len(bipartition) == 2 and all(np.ndim(part) == 1 for part in bipartition):
            qubits_A, qubits_B = bipartition
            qubits_A = list(qubits_A)
        else:
            qubits_A = list(bipartition)
            qubits_B = [i for i in range(self.n_qubits) if i not in qubits_A]
        
        if len(qubits_A) + len(qubits_B) != self.n_qubits:
            raise ValueError("Bipartition must cover all qubits exactly once")
        if set(qubits_A) & set(qubits_B):
            raise ValueError("qubits_A and qubits_B must be disjoint")
        
        return self.von_neumann_entropy(keep_qubits=qubits_A, base=base)