# -*- coding: utf-8 -*-
"""
Created on Thursday Dec 03, 2026

Quantum-trajectory (Monte Carlo wavefunction) simulation of noisy circuits
    every run keeps a pure state vector; after each gate one Kraus operator of each error channel is sampled
    with probability ||K psi||^2. The average over trajectories of |psi><psi| is exactly E(rho), so expectation
    values converge as 1/sqrt(n_trajectories) while memory stays 2^n (scales to many more qubits than rho).

References: J. Dalibard, Y. Castin, K. Molmer, Phys. Rev. Lett. 68, 580 (1992);
            H. J. Carmichael, An Open Systems Approach to Quantum Optics (1993)
"""
import numpy as np
from Qsun.Qcircuit import Qubit

def run_trajectories(circuit_fn, qubit_num, noise_model, n_trajectories=500, observable=None, density=False):
    """
    circuit_fn(circuit) applies the gates of the circuit to the Wavefunction it receives
    observable(circuit) -> float, e.g. lambda c: pauli_string_expectation(c, 'ZZ')
    return dict: mean and standard error of the observable, averaged probabilities,
                 and the averaged density matrix if density=True (small n)
    """
    values, probs, rho = [], 0, 0
    for t in range(n_trajectories):
        circuit = Qubit(qubit_num, noise=noise_model)
        circuit_fn(circuit)
        probs = probs + circuit.probabilities()
        if observable is not None:
            values.append(observable(circuit))
        if density:
            psi = np.asarray(circuit.amplitude, dtype=complex)
            rho = rho + np.outer(psi, psi.conj())
    out = {'probabilities': probs/n_trajectories, 'n_trajectories': n_trajectories}
    if observable is not None:
        values = np.array(values)
        out['mean'] = float(values.mean())
        out['stderr'] = float(values.std(ddof=1)/np.sqrt(n_trajectories)) if n_trajectories > 1 else 0.0
        out['values'] = values
    if density:
        out['density'] = rho/n_trajectories
    return out
