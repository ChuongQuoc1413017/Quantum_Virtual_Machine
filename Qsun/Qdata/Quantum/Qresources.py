# -*- coding: utf-8 -*-
"""
Created on Saturday Dec 05, 2026

Resource-type complexity of a pure quantum state |psi> on n qubits
    - stabilizer_magic       : stabilizer Renyi-2 entropy M_2 = -log2( sum_P <psi|P|psi>^4 / 2^n ) (bits):
                               0 for stabilizer states, log2(4/3) for |T> = T|+>
    - collective_spin_qfi    : normalized quantum Fisher information of the collective spin,
                               max_n F_Q[psi, J_n] / n^2 in [1/n, 1], F_Q = 4 Var_psi(J_n), J_n = 1/2 sum_i n . sigma_i
                               (1/n product states, (3n-2)/n^2 W states, 1 GHZ states): multipartite entanglement
    - mps_bond_dimension     : smallest bond dimension of a matrix-product state with discarded weight < epsilon
                               at every cut (maximum over the cuts): the cost of a tensor-network simulation
    - mps_bond_entropy       : log2 of that bond dimension (bits)

References: C. Pere, arXiv:2509.16410 (2025), Section 4.2 (Eq. 7) and Table 5;
            L. Leone, S. F. E. Oliviero, A. Hamma, Phys. Rev. Lett. 128, 050402 (2022) (stabilizer Renyi entropy);
            L. Pezze, A. Smerzi et al., Rev. Mod. Phys. 90, 035005 (2018) (QFI and multipartite entanglement);
            G. Vidal, Phys. Rev. Lett. 91, 147902 (2003)
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qanalysis.Qresources import stabilizer_renyi_entropy
from Qsun.Qdata.Quantum.Qentanglement import state_vector

def stabilizer_magic(state, max_qubits=12):
    """stabilizer Renyi-2 entropy M_2 in bits (needs 4^n memory: n <= max_qubits)"""
    return stabilizer_renyi_entropy(Wavefunction(None, state_vector(state)), alpha=2, max_qubits=max_qubits)

def _collective_spin(psi, n):
    """<J_a> and <J_a J_b> for a, b in x, y, z with J_a = 1/2 sum_i sigma_a^(i)"""
    m = psi.reshape([2]*n)
    def apply(op, q, v):
        v = np.moveaxis(v, q, 0)
        v = np.tensordot(op, v, axes=(1, 0))
        return np.moveaxis(v, 0, q)
    paulis = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
    J = []
    for P in paulis:
        J.append(sum(apply(P, q, m) for q in range(n))/2)            # J_a |psi>
    first = np.array([np.vdot(m, Ja).real for Ja in J])
    second = np.array([[np.vdot(Ja, Jb) for Jb in J] for Ja in J])    # <J_a J_b> = <J_a psi | J_b psi>
    return first, second

def collective_spin_qfi(state):
    """max over directions of F_Q[psi, J_n] / n^2 = lambda_max(M) / n^2, M_ab = 4 Re(<J_a J_b> - <J_a><J_b>)"""
    psi = state_vector(state)
    n = len(psi).bit_length() - 1
    first, second = _collective_spin(psi, n)
    M = 4*(second.real - np.outer(first, first))
    M = (M + M.T)/2
    return float(np.linalg.eigvalsh(M)[-1]/n**2)

def mps_bond_dimension(state, epsilon=1e-2):
    """max over the cuts 1..n-1 of the smallest k with discarded Schmidt weight sum_{i > k} s_i^2 < epsilon"""
    psi = state_vector(state)
    n = len(psi).bit_length() - 1
    bond = 1
    for cut in range(1, n):
        s = np.linalg.svd(psi.reshape(2**cut, -1), compute_uv=False)**2
        tail = np.concatenate([np.cumsum(s[::-1])[::-1][1:], [0.0]])    # weight discarded when keeping i + 1 values
        bond = max(bond, int(np.argmax(tail < epsilon)) + 1)
    return bond

def mps_bond_entropy(state, epsilon=1e-2):
    """log2 of the MPS bond dimension (bits needed per bond index)"""
    return float(np.log2(mps_bond_dimension(state, epsilon)))
