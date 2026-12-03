# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum Phase Estimation (QPE)
    U|u> = exp(2*pi*i*phi)|u>  ->  estimate phi with n_count counting qubits
Circuit: |0>^n_count |u>  --H-->  controlled-U^(2^k)  --IQFT-->  measure the counting register

Reference: A. Y. Kitaev, arXiv:quant-ph/9511026 (1995); Nielsen & Chuang, Section 5.2
"""
import numpy as np
from Qsun.Qwave import Wavefunction
from Qsun.Qgates import H, CUnitary
from Qsun.Qmeas import register_probabilities, measure_register
from Qsun.Qalgorithms.Qfourier import IQFT

def QPE(unitary, eigenstate, n_count):
    """Build the QPE circuit and return the wavefunction
    unitary: 2**m x 2**m matrix, eigenstate: vector of length 2**m (any state is allowed),
    qubits 0..n_count-1 are the counting register, the last m qubits hold the eigenstate"""
    unitary = np.asarray(unitary, dtype=complex)
    eigenstate = np.asarray(eigenstate, dtype=complex)
    m = int(np.log2(len(eigenstate)))
    if unitary.shape != (2**m, 2**m):
        raise TypeError("The unitary and the eigenstate must have matching dimensions")
    amplitude_vector = np.zeros(2**(n_count+m), dtype=complex)
    amplitude_vector[:2**m] = eigenstate/np.linalg.norm(eigenstate)      # |0...0>|u>
    circuit = Wavefunction(None, amplitude_vector)
    counting = list(range(n_count))
    targets = list(range(n_count, n_count+m))
    for q in counting:
        H(circuit, q)
    power = unitary
    for q in reversed(counting):
        # counting qubit q has weight 2**(n_count-1-q): controlled-U^(2**(n_count-1-q))
        CUnitary(circuit, q, targets, power)
        power = power @ power
    IQFT(circuit, counting)
    return circuit

def estimate_phase(unitary, eigenstate, n_count, n_samples=None):
    """return the estimated phase phi in [0, 1) and the probabilities of the counting register
    n_samples = None: take the most probable outcome, otherwise the most frequent of n_samples shots"""
    circuit = QPE(unitary, eigenstate, n_count)
    probs = register_probabilities(circuit, range(n_count))
    if n_samples is None:
        y = int(np.argmax(probs))
    else:
        states, counts = measure_register(circuit, range(n_count), n_samples)
        y = int(states[np.argmax(counts)], 2)
    return y/2**n_count, probs
