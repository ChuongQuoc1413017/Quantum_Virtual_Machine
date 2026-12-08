# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Hamiltonians as a list of Pauli terms: [(coefficient, 'pauli string'), ...]
    e.g. 2-qubit transverse-field Ising: [(-1.0, 'ZZ'), (-0.5, 'XI'), (-0.5, 'IX')]
one character per qubit, qubit 0 first (most significant bit, same convention as Qsun)
"""
import numpy as np
from Qsun.Qwave import basis_bits
from Qsun.Qmeas import pauli_string_expectation

_PAULI = {'I': np.eye(2), 'X': np.array([[0, 1], [1, 0]]),
          'Y': np.array([[0, -1j], [1j, 0]]), 'Z': np.diag([1, -1])}

def num_qubits(hamiltonian):
    return len(hamiltonian[0][1])

def expectation(wavefunction, hamiltonian):
    """<psi|H|psi>"""
    return float(sum(c*pauli_string_expectation(wavefunction, p) for c, p in hamiltonian))

def hamiltonian_matrix(hamiltonian):
    """dense 2**n x 2**n matrix (only for small n: exact reference)"""
    n = num_qubits(hamiltonian)
    H = np.zeros((2**n, 2**n), dtype=complex)
    for c, p in hamiltonian:
        m = np.array([[1.0]])
        for ch in p:
            m = np.kron(m, _PAULI[ch])
        H += c*m
    return H

def ground_state(hamiltonian):
    """exact ground-state energy and state (small n)"""
    eigvals, eigvecs = np.linalg.eigh(hamiltonian_matrix(hamiltonian))
    return float(eigvals[0]), eigvecs[:, 0]

def is_diagonal(hamiltonian):
    return all(set(p) <= {'I', 'Z'} for c, p in hamiltonian)

def diagonal(hamiltonian):
    """energies of all basis states for a Hamiltonian made of I and Z only (vectorized)"""
    if not is_diagonal(hamiltonian):
        raise TypeError("diagonal() only works for Hamiltonians made of I and Z")
    n = num_qubits(hamiltonian)
    spins = 1 - 2*basis_bits(n).astype(float)         # Z eigenvalue: |0> -> +1, |1> -> -1
    energy = np.zeros(2**n)
    for c, p in hamiltonian:
        positions = [q for q, ch in enumerate(p) if ch == 'Z']
        energy += c*np.prod(spins[:, positions], axis=1) if positions else c
    return energy

def transverse_field_ising(qubit_num, J=1.0, h=1.0, periodic=False):
    """H = -J sum Z_i Z_i+1 - h sum X_i"""
    hamiltonian = []
    for i in range(qubit_num - 1 + int(periodic and qubit_num > 2)):
        p = ['I']*qubit_num
        p[i] = p[(i+1) % qubit_num] = 'Z'
        hamiltonian.append((-J, ''.join(p)))
    for i in range(qubit_num):
        p = ['I']*qubit_num
        p[i] = 'X'
        hamiltonian.append((-h, ''.join(p)))
    return hamiltonian

def heisenberg(qubit_num, J=1.0, periodic=False):
    """H = J sum (X_i X_i+1 + Y_i Y_i+1 + Z_i Z_i+1)"""
    hamiltonian = []
    for i in range(qubit_num - 1 + int(periodic and qubit_num > 2)):
        for ch in 'XYZ':
            p = ['I']*qubit_num
            p[i] = p[(i+1) % qubit_num] = ch
            hamiltonian.append((J, ''.join(p)))
    return hamiltonian

def ising_hamiltonian(h, J, offset=0.0):
    """H = sum_i h_i Z_i + sum_{i<j} J_ij Z_i Z_j + offset"""
    h = np.asarray(h, dtype=float)
    J = np.asarray(J, dtype=float)
    n = len(h)
    # Updated on Wednesday Dec 09, 2026: a constant cost (all h, J and offset zero) gave an empty list, whose
    # number of qubits could not be read (num_qubits, diagonal and QAOA failed); it is now [(0.0, 'I...I')]
    hamiltonian = [(offset, 'I'*n)] if offset != 0 or not (np.any(h) or np.any(J)) else []
    for i in range(n):
        if h[i] != 0:
            p = ['I']*n
            p[i] = 'Z'
            hamiltonian.append((h[i], ''.join(p)))
    for i in range(n):
        for j in range(i+1, n):
            if J[i, j] != 0:
                p = ['I']*n
                p[i] = p[j] = 'Z'
                hamiltonian.append((J[i, j], ''.join(p)))
    return hamiltonian
