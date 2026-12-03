# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum resources of a pure state beyond entanglement
    Coherence (resource theory of coherence, computational basis):
        - l1_coherence: C_l1 = sum_{i != j} |rho_ij| = (sum_i |psi_i|)^2 - 1
        - relative_entropy_coherence: C_r = S(diag rho) - S(rho) = Shannon entropy of the probabilities (pure state)
        - participation_ratio: 1 / sum_i p_i^2 (number of basis states effectively occupied)
    Magic / non-stabilizerness (resource for universal quantum computation beyond Clifford circuits):
        - pauli_spectrum: |<psi|P|psi>| for all 4^n Pauli strings, computed with Walsh-Hadamard transforms
          (<psi|X^x Z^z|psi> = sum_k (-1)^{z.k} conj(psi_{k xor x}) psi_k),  cost O(n 4^n)
        - stabilizer_renyi_entropy: M_alpha = (1-alpha)^-1 log2 sum_P (<P>^2/2^n)^alpha - n,  M = 0 iff stabilizer state
        - is_stabilizer_state

References: T. Baumgratz, M. Cramer, M. B. Plenio, Phys. Rev. Lett. 113, 140401 (2014);
            A. Streltsov, G. Adesso, M. B. Plenio, Rev. Mod. Phys. 89, 041003 (2017);
            L. Leone, S. F. E. Oliviero, A. Hamma, Phys. Rev. Lett. 128, 050402 (2022);
            V. Veitch, S. A. H. Mousavian, D. Gottesman, J. Emerson, New J. Phys. 16, 013009 (2014)
"""
import numpy as np

def _psi(wavefunction):
    amplitude = np.asarray(wavefunction.amplitude, dtype=complex)
    return amplitude/np.linalg.norm(amplitude), len(amplitude).bit_length() - 1

def l1_coherence(wavefunction):
    psi, n = _psi(wavefunction)
    return float(np.sum(np.abs(psi))**2 - 1)

def relative_entropy_coherence(wavefunction):
    psi, n = _psi(wavefunction)
    p = np.abs(psi)**2
    p = p[p > 1e-15]
    return float(-np.sum(p*np.log2(p)))

def participation_ratio(wavefunction):
    psi, n = _psi(wavefunction)
    return float(1/np.sum(np.abs(psi)**4))

def _walsh_hadamard(V):
    """unnormalized Walsh-Hadamard transform along the last axis (length 2^n)"""
    V = V.copy()
    rows, d = V.shape
    h = 1
    while h < d:
        V = V.reshape(rows, -1, 2, h)
        a = V[:, :, 0, :].copy()
        b = V[:, :, 1, :]
        V[:, :, 0, :] = a + b
        V[:, :, 1, :] = a - b
        V = V.reshape(rows, d)
        h *= 2
    return V

def pauli_spectrum(wavefunction, max_qubits=12):
    """matrix E[x, z] = |<psi| X^x Z^z |psi>| for all 4^n Pauli strings (x, z: bit masks, qubit 0 = highest bit)
    the Pauli string has X on the bits of x only, Z on z only, Y where both are set"""
    psi, n = _psi(wavefunction)
    if n > max_qubits:
        raise ValueError(f"pauli_spectrum needs 4^n memory: n = {n} > max_qubits = {max_qubits}")
    d = 2**n
    k = np.arange(d)
    V = psi.conj()[k[None, :] ^ k[:, None]]*psi[None, :]      # V[x, k] = conj(psi_{k xor x}) psi_k
    return np.abs(_walsh_hadamard(V))

def stabilizer_renyi_entropy(wavefunction, alpha=2, max_qubits=12):
    """stabilizer Renyi entropy M_alpha (bits): 0 for stabilizer states, up to about n for highly magic states"""
    psi, n = _psi(wavefunction)
    d = 2**n
    xi = pauli_spectrum(wavefunction, max_qubits)**2/d        # Xi_P = <P>^2 / 2^n, sum_P Xi_P = 1
    if alpha == 1:
        xi = xi[xi > 1e-15]
        value = -np.sum(xi*np.log2(xi)) - n
    else:
        value = np.log2(np.sum(xi**alpha))/(1 - alpha) - n
    return float(max(value, 0.0))

def is_stabilizer_state(wavefunction, tol=1e-9, max_qubits=12):
    """a pure state is a stabilizer state iff exactly 2^n Pauli expectations are +-1 (equivalently M_2 = 0)"""
    E = pauli_spectrum(wavefunction, max_qubits)
    n = len(E).bit_length() - 1
    return bool(np.sum(np.abs(E - 1) < tol) == 2**n)
